"""Jobplan, Ausfuehrung, LR-Einfrieren und Statusuebersicht der finalen Runde.

    python analysis/final_jobs.py plan              # analysis/final/jobplan.csv + JOBPLAN.md
    python analysis/final_jobs.py run hp <task>     # task = Index in FP.MODELS
    python analysis/final_jobs.py run main <task>   # task = 3*Modellindex + Datensatzindex
    python analysis/final_jobs.py run bench 0
    python analysis/final_jobs.py run statenorm 0
    python analysis/final_jobs.py run synth_hp <task> | synth_main <task>
    python analysis/final_jobs.py freeze [modell ...]
    python analysis/final_jobs.py status            # gestartet/wartend/fertig/fehlgeschlagen

Idempotent: vollstaendige Ergebnisse werden uebersprungen, unvollstaendige beiseite-
gelegt und neu gerechnet, gesperrte (laufende) nicht angefasst, nichts wird
ueberschrieben.  Ein Task endet mit Exit-Code 1, wenn einer seiner Laeufe scheitert.

Einfrieren: die finalen Laeufe eines Modells holen sich die LR aus
``results/final/frozen/<modell>.json``.  Fehlt die Datei, wird sie aus den
vollstaendigen HP-Laeufen dieses Modells erzeugt -- exklusiv, also auch bei drei
parallel startenden Datensatz-Tasks genau einmal.  Fehlt ein HP-Lauf, bricht der Task
ab, statt mit einer unvollstaendigen Suche weiterzumachen.
"""
from __future__ import annotations

import csv, json, math, os, subprocess, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import final_protocol as FP  # noqa: E402
import final_train as FT  # noqa: E402
from paths import CHECKPOINTS, RESULTS, ROOT  # noqa: E402

D = FP.result_dirs(RESULTS)
KEYS = list(FP.ALL_MODELS)
PLAN_DIR = ROOT / "analysis" / "final"


# --------------------------------------------------------------------------- Einfrieren
def _exclusive_json(path: Path, obj) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=list), encoding="utf-8")
    try:
        os.link(tmp, path)                       # scheitert, wenn schon vorhanden
    except FileExistsError:
        pass
    finally:
        tmp.unlink()
    return json.loads(path.read_text(encoding="utf-8"))


def freeze(key: str) -> dict:
    f = D["frozen"] / f"{key}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    rows = []
    want_sha = FP.protocol_for(key, FP.DEV_DATASET)[1]
    for lr in FP.ALL_MODELS[key]["lr_grid"]:
        tag = FP.hp_tag(key, lr)
        st, r = FT.result_state(D["hp"] / f"{tag}.json")
        if st != "complete":
            raise RuntimeError(f"HP-Lauf {tag} ist {st} -- LR wird nicht eingefroren")
        if r["protocol_sha256"] != want_sha:
            raise RuntimeError(f"HP-Lauf {tag} stammt aus einem anderen Protokoll")
        b = r["best"]["val"] or {}
        rows.append(dict(lr=lr, tag=tag, run_id=r["run_id"], best_epoch=r["best"]["epoch"],
                         val_macro_auroc=b.get("macro_auroc", float("nan")),
                         val_accuracy=b.get("accuracy", float("nan")),
                         diverged=r["training"]["diverged"],
                         sha256=FT.sha256_file(D["hp"] / f"{tag}.json")))
    ok = [r for r in rows if not r["diverged"] and math.isfinite(r["val_macro_auroc"])]
    if not ok:
        raise RuntimeError(f"{key}: alle LRs divergiert")
    best = sorted(ok, key=lambda r: (-r["val_macro_auroc"], -r["val_accuracy"], r["lr"]))[0]
    grid = FP.ALL_MODELS[key]["lr_grid"]
    obj = dict(model_key=key, lr=best["lr"], selected_tag=best["tag"], grid=rows,
               rule=FP.LR_SELECTION, at_grid_edge=best["lr"] in (min(grid), max(grid)),
               protocol_sha256=want_sha, created_utc=FT.utc_now(),
               slurm_job=os.environ.get("SLURM_JOB_ID"))
    out = _exclusive_json(f, obj)
    print(f"  [frozen] {key}: lr={out['lr']:g}" + ("  (AM GITTERRAND)" if out["at_grid_edge"] else ""),
          flush=True)
    return out


# --------------------------------------------------------------------------- Ausfuehren
def main_task(task: int):
    key, ds = KEYS[task // len(FP.ALL_DATASETS)], FP.ALL_DATASETS[task % len(FP.ALL_DATASETS)]
    return key, ds


def run(phase: str, task: int, device="cuda") -> int:
    bad = 0
    if phase == "hp":
        key = KEYS[task]
        for lr in FP.ALL_MODELS[key]["lr_grid"]:
            spec = FT.RunSpec(tag=FP.hp_tag(key, lr), kind="hp", model_key=key,
                              dataset=FP.DEV_DATASET, seed=FP.DEV_SEED, lr=lr, out_dir=D["hp"])
            bad += FT.run_one(spec, device) in ("failed",)
    elif phase == "main":
        key, ds = main_task(task)
        fz = freeze(key)
        src = dict(file=f"frozen/{key}.json", sha256=FT.sha256_file(D["frozen"] / f"{key}.json"),
                   selected_tag=fz["selected_tag"], at_grid_edge=fz["at_grid_edge"])
        for s in FP.SEEDS:
            spec = FT.RunSpec(tag=FP.final_tag(key, ds, s), kind="final", model_key=key, dataset=ds,
                              seed=s, lr=fz["lr"], lr_source=src, out_dir=D["main"],
                              ckpt_dir=Path(CHECKPOINTS) / "final")
            bad += FT.run_one(spec, device) in ("failed",)
    elif phase == "bench":
        import final_bench
        bad += final_bench.main() != 0
    elif phase == "statenorm":
        import final_statenorm
        bad += final_statenorm.main() != 0
    elif phase in ("synth_hp", "synth_main"):
        import final_synth
        bad += final_synth.run_task(phase.split("_")[1], task, device)
    else:
        raise ValueError(phase)
    print(f"Task {phase}/{task}: {'OK' if not bad else f'{bad} fehlgeschlagen'}", flush=True)
    return 1 if bad else 0


# --------------------------------------------------------------------------- Plan
# Minuten je 10.000 Trainingsbilder fuer einen 40-Epochen-Lauf auf der RTX 3080 (gemessen:
# GPU-Smoke 25.09. und finale Laeufe 28.09.; Patch-HORN aus P1, Bottleneck aus l4bn geschaetzt)
MIN_PER_10K = dict(multistage=0.40, tinycnn=0.08, resnet=0.30, horn=0.70, bottleneck=0.12)
R18_MIN_PER_10K = 0.85
N_TRAIN = dict(bloodmnist=11959, pathmnist=89996, organamnist=34561, dermamnist=7007,
               octmnist=97477, retinamnist=1080, tissuemnist=165466, organsmnist=13932)


def est_minutes(key, ds, timing_file=None):
    """Gemessen, wenn vorhanden; sonst die PathMNIST-Messung nach Trainingsgroesse skaliert;
    sonst die Tabelle oben.  +0,5 bis 0,7 min fuer Laden, Audit, Test, Checkpoint."""
    t = Path(timing_file) if timing_file else PLAN_DIR / "timing.json"
    if t.exists():
        rows = json.loads(t.read_text(encoding="utf-8"))["rows"]
        r = rows.get(f"{key}/{ds}")
        if r:
            return r["est_run_s"] / 60 + 0.5
        r = rows.get(f"{key}/{FP.DEV_DATASET}")
        if r:
            return r["est_run_s"] / 60 * N_TRAIN[ds] / N_TRAIN[FP.DEV_DATASET] + 0.7
    rate = R18_MIN_PER_10K if key == "resnet18" else MIN_PER_10K[FP.ALL_MODELS[key]["arch"]]
    return rate * N_TRAIN[ds] / 1e4 + 0.7


KIND_LABEL = {"hp": "LR-Suche", "main": "final", "bench": "Benchmark", "synth_hp": "Synthetik-Suche",
              "synth_main": "Synthetik final", "statenorm": "Zustandsnorm/PR",
              "bench_ext": "Benchmark (Erweiterung)", "statenorm_ext": "Zustandsnorm/PR (Erweiterung)"}


def plan_rows():
    """Eine Zeile je Einheit, in genau der Prioritaetsreihenfolge der Worker."""
    import final_worker as FW
    rows = []
    for pos, u in enumerate(FW.units(), 1):
        k = u["kind"]
        key = u.get("key", "alle")
        if k in ("hp", "main"):
            prio = FP.ALL_MODELS[key]["priority"]
        else:
            prio = "A" if k in ("bench", "bench_ext") else "B"
        dep = {"hp": "Smoke-Gate", "bench": "Smoke-Gate", "bench_ext": "Smoke-Gate",
               "main": f"LR-Suche {key} vollstaendig",
               "synth_hp": "Smoke-Gate", "synth_main": f"Synthetik-Suche {key} vollstaendig",
               "statenorm": "alle 60 MultiStage-Laeufe",
               "statenorm_ext": "alle 480 Oszillator-Laeufe"}[k]
        res = "results/" + Path(u["result"]).relative_to(RESULTS).as_posix()
        ck = f"{CHECKPOINTS}/final/{Path(u['result']).stem}.pt" if k == "main" else "—"
        lr = f"{u['lr']:g}" if "lr" in u else ("eingefroren" if k in ("main", "synth_main") else "—")
        rows.append(dict(queue_pos=pos, job="fworker", kind=KIND_LABEL[k], priority=prio,
                         dataset=u.get("ds", FP.DEV_DATASET if k == "hp" else ("synth" if k.startswith("synth") else "alle")),
                         model=key, seed=u.get("seed", FP.DEV_SEED if k == "hp" else "—"), lr=lr,
                         est_min=round(float(u["est"]), 1), depends_on=dep, result=res, checkpoint=ck))
    return rows


def write_plan(n_workers=6, hours=4):
    rows = plan_rows()
    PLAN_DIR.mkdir(parents=True, exist_ok=True)
    with open(PLAN_DIR / "jobplan.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    by = {}
    for r in rows:
        by.setdefault((r["kind"], r["priority"]), []).append(r)
    timing = (PLAN_DIR / "timing.json").exists()
    tot = sum(float(r["est_min"]) for r in rows)
    tot_a = sum(float(r["est_min"]) for r in rows if r["priority"] == "A")
    L = ["# Jobplan der finalen Runde", "",
         f"> Erzeugt von `analysis/final_jobs.py plan`. Protokoll-SHA-256 v1 `{FP.protocol_sha256()[:16]}…`, Erweiterung `{FP.ext_protocol_sha256()[:16]}…`. "
         "Eine Zeile je Lauf, in Abarbeitungsreihenfolge: [`analysis/final/jobplan.csv`](analysis/final/jobplan.csv).",
         "> Laufzeiten: " + ("gemessen im GPU-Smoke-Test auf RTX 3080 (`analysis/final/timing.json`), "
                             "je Lauf 40 × (Epoche + Validierung) + 0,7 min für Laden, Audit, Test, Checkpoint."
                             if timing else "grobe Schätzung aus E20–E30, bis der GPU-Smoke-Test gelaufen ist."),
         "", "## Ausführung", "",
         f"`scripts/final_submit.sh` schickt **{n_workers} Worker** (SLURM-Array `fworker`, je eine RTX 3080, "
         f"Zeitlimit {hours} h, `--signal=TERM@180`). Jeder Worker nimmt die erste lauffähige Einheit aus der "
         "Liste unten (Sperrdatei je Lauf), bis nichts mehr übrig ist. Reihenfolge: Smoke-Gate → LR-Suche → "
         "finale Läufe Priorität A **seed-weise** (Seed 1 für alle Modelle und Datensätze, dann Seed 2 …) → "
         "Benchmark → Priorität B. Ein Lauf startet nur, wenn seine geschätzte Laufzeit × 1,5 noch ins "
         "Zeitlimit passt. Abgebrochene Läufe hinterlassen kein Ergebnis und werden vom nächsten Worker neu "
         "gerechnet; ein erneutes `final_submit.sh` setzt einfach fort.", "",
         "| Einheit | Priorität | Läufe | GPU-Zeit (geschätzt) | abhängig von |", "|---|---|---:|---:|---|"]
    for (kind, pr), rs in by.items():
        mins = sum(float(r["est_min"]) for r in rs)
        deps = sorted({r["depends_on"].split(" ")[0] + (" …" if " " in r["depends_on"] else "") for r in rs})
        L.append(f"| {kind} | {pr} | {len(rs)} | {mins / 60:.2f} h | {', '.join(deps)} |")
    L += [f"| **gesamt** | | **{len(rows)}** | **{tot / 60:.1f} h** (davon A: {tot_a / 60:.1f} h) | |", "",
          f"Bei {n_workers} gleichzeitig laufenden Workern ≈ {tot / 60 / n_workers:.1f} h Rechenzeit; "
          "die eigentliche Unbekannte ist die Wartezeit in der Warteschlange (siehe `squeue --start`).", ""]
    (ROOT / "JOBPLAN.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"{len(rows)} Laeufe, geschaetzt {tot / 60:.1f} GPU-h (A: {tot_a / 60:.1f} h) -> analysis/final/jobplan.csv, JOBPLAN.md")
    return rows


# --------------------------------------------------------------------------- Status
def _sacct():
    sub = D["base"] / "submitted.json"
    if not sub.exists():
        return {}
    ids = json.loads(sub.read_text(encoding="utf-8"))
    try:
        out = subprocess.run(["sacct", "-n", "-P", "-X", "-j", ",".join(map(str, ids.values())),
                              "-o", "JobID,JobName,State"], capture_output=True, text=True,
                             timeout=60).stdout
    except Exception:
        return {}
    st = {}
    for line in out.splitlines():
        jid, name, state = (line.split("|") + ["", "", ""])[:3]
        st.setdefault(name, []).append((jid, state.split()[0] if state else ""))
    return st


def status():
    """Uebersicht: abgeschlossen / laeuft / wartet / fehlgeschlagen / erneut zu starten."""
    import final_worker as FW
    rows = plan_rows()
    cats = ["abgeschlossen", "laeuft", "wartet", "fehlgeschlagen", "erneut zu starten"]
    per_kind = {}
    todo = []
    for r in rows:
        p = Path(RESULTS) / Path(r["result"]).relative_to("results")
        lk = p.with_name(p.name + ".lock")
        marker = p.name.endswith("_done.json")
        complete = p.exists() if marker else FT.result_state(p)[0] == "complete"
        if complete:
            c = "abgeschlossen"
        elif lk.exists():
            try:
                job = json.loads(lk.read_text(encoding="utf-8")).get("slurm_job")
            except Exception:
                job = None
            c = "laeuft" if FW._job_alive(job) else "erneut zu starten"
        elif list(p.parent.glob(p.stem + ".failed-*.json")) or (p.exists() and not marker):
            c = "fehlgeschlagen"
        else:
            c = "wartet"
        per_kind.setdefault(r["kind"], dict.fromkeys(cats, 0))[c] += 1
        if c in ("fehlgeschlagen", "erneut zu starten"):
            todo.append((r["queue_pos"], r["kind"], p.name, c))
    print(f"{'Einheit':18} " + " ".join(f"{c:>17}" for c in cats))
    tot = dict.fromkeys(cats, 0)
    for k, d in per_kind.items():
        print(f"{k:18} " + " ".join(f"{d[c]:>17}" for c in cats))
        for c in cats:
            tot[c] += d[c]
    print(f"{'gesamt':18} " + " ".join(f"{tot[c]:>17}" for c in cats))
    sa = _sacct()
    if sa:
        print("\nSLURM:")
        for name, js in sorted(sa.items()):
            st = {}
            for _, x in js:
                st[x] = st.get(x, 0) + 1
            print(f"  {name:22} " + ", ".join(f"{k} {v}" for k, v in st.items()))
    if todo:
        print(f"\nFehlgeschlagen oder erneut zu starten ({len(todo)}) -- ein neuer Worker nimmt sie auf:")
        for pos, k, f, c in todo[:80]:
            print(f"  #{pos:<4} {k:16} {f:55} {c}")
    return tot


def verify_checkpoints():
    """Jeder vollstaendige finale Lauf: existiert sein Checkpoint, und passt der SHA-256?"""
    ck = Path(CHECKPOINTS) / "final"
    ok, bad = 0, []
    for p in sorted(D["main"].glob("final_*_s[0-9].json")):
        st, r = FT.result_state(p)
        if st != "complete":
            continue
        c = ck / r["checkpoint"]["file"] if "checkpoint" in r else None
        if c is None or not c.exists():
            bad.append((p.name, "Checkpoint fehlt"))
        elif FT.sha256_file(c) != r["checkpoint"]["sha256"]:
            bad.append((p.name, "SHA-256 weicht ab"))
        else:
            ok += 1
    print(f"{ok} Checkpoints passen zu ihrem Ergebnis, {len(bad)} nicht")
    for n, why in bad:
        print(f"  {n}: {why}")
    return 1 if bad else 0


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["verify"]:
        raise SystemExit(verify_checkpoints())
    if not a:
        print(__doc__); raise SystemExit(2)
    if a[0] == "plan":
        write_plan()
    elif a[0] == "run":
        import torch
        raise SystemExit(run(a[1], int(a[2]), "cuda" if torch.cuda.is_available() else "cpu"))
    elif a[0] == "freeze":
        for k in (a[1:] or KEYS):
            freeze(k)
    elif a[0] == "status":
        status()
    else:
        print(__doc__); raise SystemExit(2)
