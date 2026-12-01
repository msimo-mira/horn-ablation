"""Auswertung der eingefrorenen finalen Matrix -> FINAL_ERGEBNISSE.md + JSON/CSV.

    python analysis/final_report.py                    # bricht ab, wenn A-Laeufe fehlen
    python analysis/final_report.py --allow-incomplete # vorlaeufiger Bericht, klar markiert

Vor jeder Zahl wird geprueft: alle Laeufe vollstaendig und vom Typ ``final``, derselbe
Protokoll-Hash, dieselben Split-Pruefsummen je Datensatz, sauberer Git-Stand, MedMNIST-
Datei gegen ``medmnist.INFO`` geprueft.  Statistik wie vorab festgelegt
(``FINAL_PROTOKOLL.md`` §10): Mittelwert +- SD ueber 5 Seeds, gepaarte Seed-Differenzen
mit 95-%-t-Intervall, deskriptiv, ohne Multiplizitaetskorrektur.
"""
from __future__ import annotations

import csv, json, math, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import final_protocol as FP  # noqa: E402
import final_train as FT  # noqa: E402
from paths import RESULTS, ROOT  # noqa: E402
from stats import T975  # noqa: E402

D = FP.result_dirs(RESULTS)
OUT = D["base"] / "report"
# Nur die Auswertung der Repo-Ergebnisse darf FINAL_ERGEBNISSE.md im Repo ersetzen; mit
# umgebogenem HORN_RESULTS (Tests, Cluster) bleibt der Bericht neben den Ergebnissen.
MD = ROOT / "FINAL_ERGEBNISSE.md" if Path(RESULTS).resolve() == (ROOT / "results").resolve() \
    else OUT / "FINAL_ERGEBNISSE.md"
SCALE = dict(macro_auroc=100, accuracy=100, macro_f1=100, balanced_accuracy=100, nll=1)
UNIT = dict(macro_auroc="P", accuracy="P", macro_f1="P", balanced_accuracy="P", nll="")
DS_LABEL = dict(bloodmnist="BloodMNIST", pathmnist="PathMNIST", organamnist="OrganAMNIST")


def load():
    runs, missing, problems = {}, [], []
    for key in FP.MODELS:
        for ds in FP.DATASETS:
            for s in FP.SEEDS:
                p = D["main"] / f"{FP.final_tag(key, ds, s)}.json"
                st, r = FT.result_state(p)
                if st != "complete":
                    missing.append((key, ds, s, st)); continue
                runs[(key, ds, s)] = r
    sha = FP.protocol_sha256()
    md5 = {}
    for (key, ds, s), r in runs.items():
        tag = r["tag"]
        if r["kind"] != "final":
            problems.append(f"{tag}: kind={r['kind']}")
        if r["protocol_sha256"] != sha:
            problems.append(f"{tag}: anderes Protokoll ({r['protocol_sha256'][:10]})")
        if r["environment"]["git"].get("dirty"):
            problems.append(f"{tag}: Arbeitsbaum war nicht sauber")
        if r["dataset"].get("file_md5_matches_medmnist_info") is False:
            problems.append(f"{tag}: MedMNIST-Datei weicht von medmnist.INFO ab")
        md5.setdefault(ds, set()).add(json.dumps(r["dataset"]["split_md5"], sort_keys=True))
        if r["training"]["diverged"]:
            problems.append(f"{tag}: divergiert")
    for ds, s in md5.items():
        if len(s) > 1:
            problems.append(f"{ds}: {len(s)} verschiedene Split-Pruefsummen")
    commits = sorted({r["environment"]["git"]["commit"][:10] for r in runs.values()})
    gpus = sorted({r["environment"]["gpu_name"] or "?" for r in runs.values()})
    return runs, missing, problems, commits, gpus


def paired(runs, a, b, ds, metric):
    seeds = [s for s in FP.SEEDS if (a, ds, s) in runs and (b, ds, s) in runs]
    d = np.array([runs[(a, ds, s)]["test"][metric] - runs[(b, ds, s)]["test"][metric]
                  for s in seeds]) * SCALE[metric]
    if len(d) < 2:
        return None
    se = d.std(ddof=1) / math.sqrt(len(d))
    t = T975[len(d)]
    return dict(n=len(d), mean=float(d.mean()), lo=float(d.mean() - t * se),
                hi=float(d.mean() + t * se), per_seed=[float(x) for x in d], seeds=seeds)


def agg(runs, key, ds):
    rs = [runs[(key, ds, s)] for s in FP.SEEDS if (key, ds, s) in runs]
    if not rs:
        return None
    out = dict(n=len(rs), model_key=key, dataset=ds,
               params=rs[0]["model_info"]["params"]["allocated_trainable"],
               params_grad_active=rs[0]["model_info"]["grad_audit"]["grad_active_params"],
               macs=rs[0]["model_info"]["analytic_conv_linear_macs"]["total"],
               state=rs[0]["model_info"]["state"]["state_elements_per_sample"],
               lr=rs[0]["config"]["lr"])
    for m in FP.METRICS:
        v = np.array([r["test"][m] for r in rs])
        out[m] = dict(mean=float(v.mean()), sd=float(v.std(ddof=1)) if len(v) > 1 else float("nan"))
    for name, f in (("train_time_s", lambda r: r["training"]["train_time_s"]),
                    ("best_epoch", lambda r: r["best"]["epoch"]),
                    ("early_aulc", lambda r: r["val_early_aulc_macro_auroc"]["value"]),
                    ("peak_vram_mib", lambda r: r["training"]["peak_vram_train_minus_dataset_bytes"] / 2 ** 20),
                    ("legacy_dev", lambda r: abs(r["test"]["macro_auroc"] - r["test"]["macro_auroc_legacy_argsort"]))):
        v = np.array([f(r) for r in rs], dtype=float)
        out[name] = dict(mean=float(v.mean()), sd=float(v.std(ddof=1)) if len(v) > 1 else float("nan"),
                         max=float(v.max()))
    return out


def bench(sha=None):
    """Neuester vollstaendiger Benchmark gewinnt (nach Erstellungszeit, nicht Dateiname)."""
    files = [p for p in D["bench"].glob("bench_*.json") if not p.name.endswith("_done.json")]
    files = [p for p in files if json.loads(p.read_text(encoding="utf-8")).get("protocol_sha256") == sha]
    files.sort(key=lambda p: json.loads(p.read_text(encoding="utf-8")).get("created_utc", ""))
    rows = {}
    for f in files:
        b = json.loads(f.read_text(encoding="utf-8"))
        if b.get("status") != "complete":
            continue
        for r in b["rows"]:
            rows[(r["model_key"], r["dataset"], r["mode"], r["batch_size"])] = dict(r, gpu=b["environment"]["gpu_name"],
                                                                                   file=f.name)
    return rows


def _flag(r):
    rm = (r or {}).get("round_medians_ms") or []
    return "†" if rm and max(rm) / min(rm) > 1.3 else ""


def fmt(x, nd=2, sign=False):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "—"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def ci(r, nd=2):
    if r is None:
        return "—"
    sig = "**" if r["lo"] * r["hi"] > 0 else ""
    return f"{sig}{r['mean']:+.{nd}f} [{r['lo']:+.{nd}f}, {r['hi']:+.{nd}f}]{sig}"


def main(allow_incomplete=False):
    runs, missing, problems, commits, gpus = load()
    miss_a = [m for m in missing if FP.MODELS[m[0]]["priority"] == "A"]
    if (miss_a or problems) and not allow_incomplete:
        print(f"ABBRUCH: {len(miss_a)} A-Laeufe fehlen, {len(problems)} Probleme")
        for p in problems[:30]:
            print("  ", p)
        for m in miss_a[:30]:
            print("   fehlt", m)
        return 1
    prelim = bool(missing or problems)
    B = bench(FP.protocol_sha256())
    frozen = {k: json.loads((D["frozen"] / f"{k}.json").read_text(encoding="utf-8"))
              for k in FP.MODELS if (D["frozen"] / f"{k}.json").exists()}
    A = {(k, ds): agg(runs, k, ds) for k in FP.MODELS for ds in FP.DATASETS}
    P = {(a, b, ds, m): paired(runs, a, b, ds, m) for a, b, _ in FP.COMPARISONS
         for ds in FP.DATASETS for m in FP.METRICS}

    L = [f"# Finale Ergebnisse — BVM 2027{' (VORLÄUFIG)' if prelim else ''}", "",
         f"> Erzeugt von `analysis/final_report.py` am {FT.utc_now()}. Protokoll `{FP.PROTOCOL_VERSION}` "
         f"(SHA-256 `{FP.protocol_sha256()[:16]}…`), Commit(s) {', '.join(f'`{c}`' for c in commits)}, "
         f"GPU {', '.join(gpus)}. {len(runs)} von {len(FP.MODELS) * len(FP.DATASETS) * len(FP.SEEDS)} "
         "finalen Läufen vollständig.", ""]
    if prelim:
        L += ["> **Vorläufig:** " + (f"{len(missing)} Läufe fehlen" if missing else "") +
              (f"; {len(problems)} Prüfungen nicht bestanden" if problems else "") +
              ". Diese Zahlen sind nicht die eingefrorene Matrix.", ""]
    L += ["**Prüfungen:** " + ("alle bestanden — gleicher Protokoll-Hash, identische Split-Prüfsummen je "
                               "Datensatz, sauberer Git-Stand, MedMNIST-Dateien gegen `medmnist.INFO` geprüft, "
                               "keine Divergenz." if not problems else "; ".join(problems[:10])), "",
          "Konventionen: Werte Mittelwert ± SD über die Seeds (n in der Tabelle). Differenzen gepaart "
          "über Seeds, 95-%-t-Intervall, **fett = Intervall schließt die Null aus**. AUROC, Accuracy, "
          "F1, Balanced Accuracy in Prozentpunkten (P), NLL absolut. Deskriptiv, ohne "
          "Multiplizitätskorrektur (6 Vergleiche × 3 Datensätze).", ""]

    L += ["## Eingefrorene Learning Rates (PathMNIST, Seed 0, nur Validierung)", "",
          "| Modell | gewählte LR | am Gitterrand | Abstand zur zweitbesten LR | Validierungs-Macro-AUROC je LR |",
          "|---|---:|---|---:|---|"]
    gaps = []
    for k, fz in frozen.items():
        grid = "  ".join(f"{g['lr']:g}: {g['val_macro_auroc']:.5f}" + (" (div.)" if g["diverged"] else "")
                         for g in fz["grid"])
        vals = sorted((g["val_macro_auroc"] for g in fz["grid"] if not g["diverged"]), reverse=True)
        gap = (vals[0] - vals[1]) * 100 if len(vals) > 1 else float("nan")
        gaps.append(gap)
        L.append(f"| {FP.MODELS[k]['label']} | {fz['lr']:g} | {'**ja**' if fz['at_grid_edge'] else 'nein'} | "
                 f"{gap:.3f} P | {grid} |")
    if gaps:
        L += ["", f"Die Validierungs-AUROC auf PathMNIST liegt nahe der Decke (≈ 0,999); die gewählte LR "
              f"schlägt die zweitbeste um höchstens {max(gaps):.3f} P. Die Auswahl folgt der vorab "
              "festgelegten Regel, trennt die benachbarten LRs aber kaum — die finalen Ergebnisse "
              "hängen deshalb nicht empfindlich an dieser Wahl, sie ist aber auch nicht als "
              "„optimal“ zu lesen."]
    L.append("")

    for ds in FP.DATASETS:
        L += [f"## {DS_LABEL[ds]}", "",
              "| Modell | n | Parameter | gradientenaktiv | Conv/Linear-MACs | Macro-AUROC | Accuracy | Macro-F1 | "
              "Balanced Acc. | NLL | Trainingszeit | beste Epoche |",
              "|---|---:|---:|---:|---:|---|---|---|---|---|---:|---:|"]
        for k in FP.MODELS:
            a = A[(k, ds)]
            if a is None:
                L.append(f"| {FP.MODELS[k]['label']} | 0 | | | | | | | | | | |"); continue
            f = lambda m, s=100, nd=2: f"{a[m]['mean'] * s:.{nd}f} ± {a[m]['sd'] * s:.{nd}f}"
            L.append(f"| {FP.MODELS[k]['label']} | {a['n']} | {a['params']:,} | {a['params_grad_active']:,} | "
                     f"{a['macs'] / 1e6:.2f} M | {f('macro_auroc')} | {f('accuracy')} | {f('macro_f1')} | "
                     f"{f('balanced_accuracy')} | {f('nll', 1, 3)} | {a['train_time_s']['mean']:.0f} s | "
                     f"{a['best_epoch']['mean']:.1f} |".replace(",", "."))
        L.append("")

    L += ["## Gepaarte Vergleiche", "",
          "| Vergleich | Datensatz | Δ Macro-AUROC | Δ Accuracy | Δ Macro-F1 | Δ Balanced Acc. | Δ NLL |",
          "|---|---|---|---|---|---|---|"]
    for a, b, what in FP.COMPARISONS:
        for ds in FP.DATASETS:
            L.append(f"| {FP.MODELS[a]['label']} − {FP.MODELS[b]['label']} ({what}) | {DS_LABEL[ds]} | "
                     + " | ".join(ci(P[(a, b, ds, m)], 3 if m == "nll" else 2) for m in FP.METRICS) + " |")
    L += ["", "### Heterogenität über die drei Datensätze (primäre Metrik Macro-AUROC)", "",
          "| Vergleich | positiv, Intervall > 0 | Intervall schließt 0 ein | negativ, Intervall < 0 | Spannweite der Mittel |",
          "|---|---:|---:|---:|---|"]
    het = {}
    for a, b, what in FP.COMPARISONS:
        rs = [P[(a, b, ds, "macro_auroc")] for ds in FP.DATASETS if P[(a, b, ds, "macro_auroc")]]
        pos = sum(r["lo"] > 0 for r in rs); neg = sum(r["hi"] < 0 for r in rs)
        means = [r["mean"] for r in rs]
        het[f"{a}-{b}"] = dict(pos=pos, neg=neg, ns=len(rs) - pos - neg, means=means)
        L.append(f"| {FP.MODELS[a]['label']} − {FP.MODELS[b]['label']} | {pos} | {len(rs) - pos - neg} | {neg} | "
                 + (f"{min(means):+.2f} … {max(means):+.2f} P" if means else "—") + " |")
    L.append("")

    if B:
        L += ["## Laufzeit und Speicher (gemessen, primäres Effizienzmaß)", "",
              f"`analysis/final_bench.py`, GPU {', '.join(sorted({r['gpu'] for r in B.values()}))}. Median über "
              "3 verschränkte Runden, ms je Bild; Peak-Speicher über dem Grundbedarf des Modells.", ""]
        for ds in FP.DATASETS:
            L += [f"### {DS_LABEL[ds]}", "",
                  "| Modell | Inferenz fp32 bs1 | Inferenz fp32 bs64 | Inferenz bf16 bs64 | Training bs64 (je Schritt) | "
                  "Durchsatz Inferenz bs64 | Peak-Speicher Training bs64 | profilierte FLOPs |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
            for k in FP.MODELS:
                g = lambda mode, bs: B.get((k, ds, mode, bs))
                i1, i64, h64, t64 = g("inference_fp32", 1), g("inference_fp32", 64), g("inference_bf16", 64), g("train_bf16", 64)
                if not i64:
                    continue
                L.append(f"| {FP.MODELS[k]['label']} | {i1['median_ms']:.2f} ms{_flag(i1)} | "
                         f"{i64['ms_per_sample']:.3f} ms{_flag(i64)} | {h64['ms_per_sample']:.3f} ms{_flag(h64)} | "
                         f"{t64['median_ms']:.1f} ms{_flag(t64)} | {i64['samples_per_s']:,.0f} /s | "
                         f"{t64['peak_mem_bytes'] / 2 ** 20:.0f} MiB | {i64['profiled_supported_flops_fwd'] / 1e6:.1f} M |"
                         .replace(",", "."))
            L.append("")
        n_unstable = sum(_flag(r) != "" for r in B.values())
        L += [f"† = Rundenmediane weichen um mehr als 30 % voneinander ab ({n_unstable} von {len(B)} Messungen); "
              "solche Werte nicht als Laufzeitunterschied lesen. Maßgeblich für die Trainingskosten sind "
              "die Trainingszeiten der finalen Läufe selbst (Tabellen oben, 5 Seeds je Zelle). Quelle: "
              + ", ".join(sorted({r["file"] for r in B.values()})) + ".", ""]
    else:
        L += ["## Laufzeit und Speicher", "", "Benchmark noch nicht vorhanden.", ""]

    dev = max((A[k]["legacy_dev"]["max"] for k in A if A[k]), default=float("nan"))
    L += ["## Nebenbefunde", "",
          f"* Alte `argsort`-AUROC gegen korrigierte Rechnung: größte Abweichung über alle finalen Läufe "
          f"**{dev * 100:.4f} P**.",
          "* Metadaten: `environment.cuda_runtime` meldet die System-`libcudart`, die per ctypes zuerst "
          "gefunden wird (auf TinyGPU 13.3), nicht die mit PyTorch gebündelte Runtime. Maßgeblich ist "
          "`cuda_torch_built_with` (12.6) zusammen mit `cuda_driver`.",
          "* Early-AULC (Mittel der Validierungs-AUROC, Epochen 1–20), deskriptiv: " +
          "; ".join(f"{DS_LABEL[ds]}: " + ", ".join(f"{FP.MODELS[k]['label']} {A[(k, ds)]['early_aulc']['mean']:.4f}"
                                                 for k in FP.MODELS if A[(k, ds)]) for ds in FP.DATASETS), ""]

    sn = sorted(p for p in D["statenorm"].glob("statenorm_*.json") if not p.name.endswith("_done.json"))
    if sn:
        s = json.loads(sn[-1].read_text(encoding="utf-8"))["summary"]
        L += ["## B2 — Zustandsnorm und Participation Ratio (vorab definiert)", "",
              "| Datensatz | Größe | dho | inertia | leaky | dho − inertia | inertia − leaky |", "|---|---|---|---|---|---|---|"]
        for ds in FP.DATASETS:
            for m in ("growth", "pr_cov", "pr_var"):
                v = lambda k: s.get(f"{ds}/{k}/{m}")
                cell = lambda k: f"{v(k)['mean']:.2f} ± {v(k)['sd']:.2f}" if v(k) and v(k).get("sd") is not None else "—"
                dd = lambda a, b: s.get(f"{ds}/{a}-{b}/{m}")
                cc = lambda r: ci(r) if r else "—"
                L.append(f"| {DS_LABEL[ds]} | {m} | {cell('ms_dho')} | {cell('ms_inertia')} | {cell('ms_leaky')} | "
                         f"{cc(dd('ms_dho', 'ms_inertia'))} | {cc(dd('ms_inertia', 'ms_leaky'))} |")
        L.append("")

    import final_synth as FS
    syn = {}
    for k in FS.KEYS:
        rs = [FT.result_state(FS.DIRS / "main" / f"{FS.main_tag(k, s)}.json")[1] for s in FS.SYNTH["seeds"]]
        rs = [r for r in rs if r and r.get("status") == "complete"]
        if rs:
            acc = np.array([r["test"]["accuracy"] for r in rs]) * 100
            t = T975.get(len(acc), 2.0)
            h = t * acc.std(ddof=1) / math.sqrt(len(acc)) if len(acc) > 1 else float("nan")
            syn[k] = dict(n=len(rs), params=rs[0]["model_info"]["params"]["allocated_trainable"],
                          acc=float(acc.mean()), ci_half=float(h),
                          train_s=float(np.mean([r["training"]["train_time_s"] for r in rs])),
                          lr=rs[0]["config"]["lr"])
    if syn:
        L += ["## B3 — Synthetischer Frequenztest mit Conv1D-Skalierung", "",
              "| Modell | Parameter | n | Test-Accuracy (95-%-KI) | LR | Trainingszeit |", "|---|---:|---:|---|---:|---:|"]
        for k, v in sorted(syn.items(), key=lambda kv: kv[1]["params"]):
            L.append(f"| {k} | {v['params']:,} | {v['n']} | {v['acc']:.2f} % ± {v['ci_half']:.2f} | {v['lr']:g} | "
                     f"{v['train_s']:.0f} s |".replace(",", "."))
        L.append("")

    if missing:
        L += ["## Fehlende Läufe", "", ", ".join(f"`{FP.final_tag(k, ds, s)}` ({st})" for k, ds, s, st in missing), ""]

    OUT.mkdir(parents=True, exist_ok=True)
    MD.write_text("\n".join(L), encoding="utf-8")
    FT.atomic_write_json(OUT / "final_report.json", dict(
        created_utc=FT.utc_now(), preliminary=prelim, protocol_sha256=FP.protocol_sha256(), commits=commits,
        gpus=gpus, n_runs=len(runs), missing=missing, problems=problems,
        aggregates={f"{k}/{ds}": v for (k, ds), v in A.items() if v},
        paired={f"{a}-{b}/{ds}/{m}": v for (a, b, ds, m), v in P.items() if v},
        heterogeneity=het, frozen_lr={k: v["lr"] for k, v in frozen.items()},
        bench={"/".join(map(str, k)): v for k, v in B.items()}, synth=syn))
    with open(OUT / "final_main_table.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "model", "n", "params", "params_grad_active", "conv_linear_macs"] +
                   [f"{m}_{x}" for m in FP.METRICS for x in ("mean", "sd")] + ["train_time_s"])
        for (k, ds), a in A.items():
            if a:
                w.writerow([ds, k, a["n"], a["params"], a["params_grad_active"], a["macs"]] +
                           [a[m][x] for m in FP.METRICS for x in ("mean", "sd")] + [a["train_time_s"]["mean"]])
    print(f"{'VORLAEUFIG: ' if prelim else ''}{len(runs)} Laeufe -> {MD.name}, {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(allow_incomplete="--allow-incomplete" in sys.argv))
