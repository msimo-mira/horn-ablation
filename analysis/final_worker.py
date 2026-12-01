"""Worker der finalen Runde: arbeitet eine gemeinsame, priorisierte Liste ab.

Warum Worker statt vieler abhaengiger Array-Jobs?  Auf TinyGPU wartet bei niedrigem
Fairshare jeder Job einzeln stundenlang in der Warteschlange.  Eine Kette Smoke ->
Suche -> finale Laeufe wuerde diese Wartezeit dreimal bezahlen.  Ein Worker dagegen
arbeitet, sobald er eine GPU hat, alles ab, was gerade lauffaehig ist.  Mehrere
Worker koordinieren sich ueber Sperrdateien auf $WORK (``O_CREAT|O_EXCL``).

Reihenfolge (die erste lauffaehige Einheit wird genommen):

1. Smoke-Gate: 37 HORN-Tests, test_final.py, final_smoke.py auf der GPU -- genau einmal
   je Commit.  Ohne bestandenes Gate startet kein Lauf.
2. LR-Suche (Welle 1, 2, 3, dann ResNet-18).
3. Finale Laeufe Prioritaet A **seed-weise**: erst Seed 1 fuer alle Modelle und
   Datensaetze, dann Seed 2 ...  Wird die Zeit knapp, gibt es so fuer alle Modelle
   vollstaendige gepaarte Seeds 1..k statt 5 Seeds fuer einige und 0 fuer andere.
4. Laufzeitbenchmark.
5. Prioritaet B: ResNet-18, synthetische Suche und finale Laeufe, Zustandsnorm/PR.

Abhaengigkeiten: finale Laeufe eines Modells erst nach vollstaendiger Suche dieses
Modells (dann wird die LR eingefroren); Zustandsnorm erst, wenn alle 60 MultiStage-
Laeufe fertig sind.  Eine Einheit startet nur, wenn ihre geschaetzte Laufzeit (x1,5)
noch in das Zeitlimit des Workers passt.  SIGTERM (``--signal=TERM@180``) beendet den
laufenden Lauf sauber: Sperre weg, kein Ergebnis -- ein anderer Worker rechnet ihn neu.
Sperren abgestuerzter Worker (SLURM-Job nicht mehr aktiv) werden erkannt und
beiseitegelegt.

    python analysis/final_worker.py --hours 4           # im SLURM-Job
    python analysis/final_worker.py --smoke-only
"""
from __future__ import annotations

import argparse, json, os, signal, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import final_jobs as FJ  # noqa: E402
import final_protocol as FP  # noqa: E402
import final_train as FT  # noqa: E402
from paths import CHECKPOINTS, ROOT  # noqa: E402

HERE = Path(__file__).resolve().parent


def log(msg):
    print(f"[{FT.utc_now()}] {msg}", flush=True)


# --------------------------------------------------------------------------- Sperren
def _job_alive(job_id) -> bool:
    if not job_id:
        return True                              # lokal: nicht entscheidbar -> als lebend werten
    if str(job_id) == os.environ.get("SLURM_JOB_ID"):
        return True
    try:
        out = subprocess.run(["squeue", "-h", "-j", str(job_id), "-o", "%A %T"], capture_output=True,
                             text=True, timeout=60).stdout
    except Exception:
        return True
    # Ist job_id zugleich die ID eines Job-Arrays, listet squeue ALLE Tasks des Arrays
    # (mehrere Zeilen). Am 28.09. hielt das eine lebende Sperre fuer verwaist, und Laeufe
    # wurden doppelt gerechnet. Deshalb nur die Zeile zaehlen, deren eigene Job-ID passt.
    alive = ("RUNNING", "COMPLETING", "PENDING", "CONFIGURING", "SUSPENDED")
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] == str(job_id) and parts[1] in alive:
            return True
    return False


def lock_path(result: Path) -> Path:
    return result.with_name(result.name + ".lock")


def clear_stale(result: Path) -> None:
    lk = lock_path(result)
    if not lk.exists():
        return
    try:
        info = json.loads(lk.read_text(encoding="utf-8"))
    except Exception:
        info = {}
    if not _job_alive(info.get("slurm_job")):
        dest = lk.with_name(lk.name + f".stale-{FT.utc_now().replace(':', '')}")
        try:
            os.replace(lk, dest)
            log(f"verwaiste Sperre beiseitegelegt: {lk.name} (Job {info.get('slurm_job')})")
        except OSError:
            pass


# --------------------------------------------------------------------------- Smoke-Gate
def commit():
    return FT.git_info().get("commit")


def smoke_gate(wait_s=2700) -> bool:
    base = FJ.D["base"]
    ok, bad = base / "smoke_ok.json", base / "smoke_failed.json"
    c = commit()

    def state():
        for f, v in ((ok, True), (bad, False)):
            if f.exists() and json.loads(f.read_text(encoding="utf-8")).get("commit") == c:
                return v
        return None

    s = state()
    if s is not None:
        return s
    lk = FT.acquire_lock(base / "smoke.json")
    if lk is None:
        log("Smoke-Gate laeuft in einem anderen Worker -- warte")
        t0 = time.time()
        while time.time() - t0 < wait_s:
            time.sleep(30)
            s = state()
            if s is not None:
                return s
            clear_stale(base / "smoke.json")
            if not lock_path(base / "smoke.json").exists():
                return smoke_gate(wait_s)
        return False
    try:
        steps = [["test_horn_v2.py"], ["test_final.py"], ["final_smoke.py", "--device", "cuda", "--timing"]]
        rcs = []
        for st in steps:
            log(f"Smoke-Gate: {' '.join(st)}")
            rc = subprocess.run([sys.executable, "-u", str(HERE / st[0]), *st[1:]]).returncode
            rcs.append(rc)
            if rc:
                break
        passed = all(r == 0 for r in rcs) and len(rcs) == len(steps)
        timing = sorted(FJ.D["smoke"].glob("*/timing.json"))
        if passed and timing:
            FT.atomic_write_json(base / "timing.json", json.loads(timing[-1].read_text(encoding="utf-8")))
        FT.atomic_write_json(ok if passed else bad, dict(commit=c, utc=FT.utc_now(), returncodes=rcs,
                                                        slurm_job=os.environ.get("SLURM_JOB_ID")))
        log(f"Smoke-Gate {'BESTANDEN' if passed else 'NICHT bestanden'} ({rcs})")
        return passed
    finally:
        try:
            os.remove(lk)
        except OSError:
            pass


# --------------------------------------------------------------------------- Einheiten
def est_minutes(key, ds):
    t = FJ.D["base"] / "timing.json"
    return FJ.est_minutes(key, ds, t if t.exists() else None)


def units():
    """Alle Einheiten in Prioritaetsreihenfolge."""
    import final_synth as FS
    U = []
    order = sorted(FP.MODELS, key=lambda k: FP.MODELS[k]["wave"])      # v1 -- unveraendert
    for k in order:
        for lr in FP.MODELS[k]["lr_grid"]:
            U.append(dict(kind="hp", key=k, lr=lr, result=FJ.D["hp"] / f"{FP.hp_tag(k, lr)}.json",
                          est=est_minutes(k, FP.DEV_DATASET)))
    a_keys = [k for k in order if FP.MODELS[k]["priority"] == "A"]
    b_keys = [k for k in order if FP.MODELS[k]["priority"] == "B"]
    for keys in (a_keys, None, b_keys):
        if keys is None:
            U.append(dict(kind="bench", result=FJ.D["bench"] / "bench_done.json", est=40))
            continue
        for s in FP.SEEDS:
            for k in keys:
                for ds in FP.DATASETS:
                    U.append(dict(kind="main", key=k, ds=ds, seed=s,
                                  result=FJ.D["main"] / f"{FP.final_tag(k, ds, s)}.json",
                                  est=est_minutes(k, ds)))
    for k in FS.KEYS:
        for lr in FS.SYNTH["lr_grid"]:
            U.append(dict(kind="synth_hp", key=k, lr=lr, result=FS.DIRS / "hp" / f"{FS.hp_tag(k, lr)}.json",
                          est=1.0))
    for s in FS.SYNTH["seeds"]:
        for k in FS.KEYS:
            U.append(dict(kind="synth_main", key=k, seed=s,
                          result=FS.DIRS / "main" / f"{FS.main_tag(k, s)}.json", est=1.0))
    U.append(dict(kind="statenorm", result=FJ.D["statenorm"] / "statenorm_done.json", est=15))
    return U + ext_units()


def ext_units():
    """Erweiterung vom 29.09. (FINAL_PROTOKOLL_ERWEITERUNG.md), hinter allen v1-Einheiten.

    Reihenfolge: LR-Suche der neuen Architekturen -> finale Laeufe seed-weise (Patch-HORN
    und Bottleneck auf allen acht Datensaetzen, die v1-Modelle der Prioritaet A auf den
    fuenf neuen) -> Benchmark aller Modelle -> ResNet-18 auf den neuen Datensaetzen ->
    Zustandsnorm/PR fuer alle drei Architekturen.
    """
    U = []
    ext = list(FP.EXT_MODELS)
    for k in ext:
        for lr in FP.EXT_MODELS[k]["lr_grid"]:
            U.append(dict(kind="hp", key=k, lr=lr, result=FJ.D["hp"] / f"{FP.hp_tag(k, lr)}.json",
                          est=est_minutes(k, FP.DEV_DATASET)))
    v1_a = [k for k in FP.MODELS if FP.MODELS[k]["priority"] == "A"]
    for s in FP.SEEDS:
        cells = [(k, ds) for k in ext for ds in FP.ALL_DATASETS] + \
                [(k, ds) for k in v1_a for ds in FP.EXT_DATASETS]
        for k, ds in cells:
            U.append(dict(kind="main", key=k, ds=ds, seed=s,
                          result=FJ.D["main"] / f"{FP.final_tag(k, ds, s)}.json", est=est_minutes(k, ds)))
    U.append(dict(kind="bench_ext", result=FJ.D["bench"] / "bench_ext_done.json", est=60))
    for s in FP.SEEDS:
        for ds in FP.EXT_DATASETS:
            U.append(dict(kind="main", key="resnet18", ds=ds, seed=s,
                          result=FJ.D["main"] / f"{FP.final_tag('resnet18', ds, s)}.json",
                          est=est_minutes("resnet18", ds)))
    U.append(dict(kind="statenorm_ext", result=FJ.D["statenorm"] / "statenorm_ext_done.json", est=30))
    return U


STATENORM_EXT_CELLS = tuple(f"{p}_{c}" for p in ("pt", "bn", "ms") for c in ("dho", "inertia", "leaky", "residual"))


def done(u) -> bool:
    if u["kind"] in ("bench", "statenorm", "bench_ext", "statenorm_ext"):
        return u["result"].exists()
    return FT.result_state(u["result"])[0] == "complete"


def ready(u):
    """(bereit, blockiert_durch_laufende_Arbeit)"""
    import final_synth as FS
    if u["kind"] == "main":
        hp = [FJ.D["hp"] / f"{FP.hp_tag(u['key'], lr)}.json" for lr in FP.ALL_MODELS[u["key"]]["lr_grid"]]
        ok = all(FT.result_state(p)[0] == "complete" for p in hp)
        return ok, (not ok) and any(lock_path(p).exists() or FT.result_state(p)[0] != "complete" for p in hp)
    if u["kind"] == "synth_main":
        hp = [FS.DIRS / "hp" / f"{FS.hp_tag(u['key'], lr)}.json" for lr in FS.SYNTH["lr_grid"]]
        ok = all(FT.result_state(p)[0] == "complete" for p in hp)
        return ok, not ok
    if u["kind"] == "statenorm":
        need = [FJ.D["main"] / f"{FP.final_tag(k, ds, s)}.json" for k in
                ("ms_dho", "ms_inertia", "ms_leaky", "ms_residual") for ds in FP.DATASETS for s in FP.SEEDS]
        ok = all(FT.result_state(p)[0] == "complete" for p in need)
        return ok, not ok
    if u["kind"] == "statenorm_ext":
        need = [FJ.D["main"] / f"{FP.final_tag(k, ds, s)}.json" for k in STATENORM_EXT_CELLS
                for ds in FP.ALL_DATASETS for s in FP.SEEDS]
        ok = all(FT.result_state(p)[0] == "complete" for p in need)
        return ok, not ok
    return True, False


def execute(u, device) -> str:
    import final_synth as FS
    k = u["kind"]
    if k == "hp":
        return FT.run_one(FT.RunSpec(tag=u["result"].stem, kind="hp", model_key=u["key"],
                                     dataset=FP.DEV_DATASET, seed=FP.DEV_SEED, lr=u["lr"],
                                     out_dir=FJ.D["hp"]), device)
    if k == "main":
        fz = FJ.freeze(u["key"])
        src = dict(file=f"frozen/{u['key']}.json",
                   sha256=FT.sha256_file(FJ.D["frozen"] / f"{u['key']}.json"),
                   selected_tag=fz["selected_tag"], at_grid_edge=fz["at_grid_edge"])
        return FT.run_one(FT.RunSpec(tag=u["result"].stem, kind="final", model_key=u["key"],
                                     dataset=u["ds"], seed=u["seed"], lr=fz["lr"], lr_source=src,
                                     out_dir=FJ.D["main"], ckpt_dir=Path(CHECKPOINTS) / "final"), device)
    if k == "synth_hp":
        return FS.train_one(u["result"].stem, "hp", u["key"], FS.SYNTH["dev_seed"], u["lr"],
                            FS.DIRS / "hp", device)
    if k == "synth_main":
        lr = FS.freeze(u["key"])["lr"]
        return FS.train_one(u["result"].stem, "main", u["key"], u["seed"], lr, FS.DIRS / "main", device)
    # bench / statenorm: einmalig, mit Sperre und Erledigt-Marker
    lk = FT.acquire_lock(u["result"])
    if lk is None:
        return "locked"
    try:
        if k == "bench":
            import final_bench; rc = final_bench.main()
        elif k == "bench_ext":
            import final_bench; rc = final_bench.main(models=list(FP.ALL_MODELS))
        elif k == "statenorm":
            import final_statenorm; rc = final_statenorm.main()
        else:
            import final_statenorm
            rc = final_statenorm.main(cells=STATENORM_EXT_CELLS, datasets=FP.ALL_DATASETS, label="ext")
        if rc == 0:
            FT.atomic_write_json(u["result"], dict(utc=FT.utc_now(), slurm_job=os.environ.get("SLURM_JOB_ID"),
                                                   commit=commit()))
        return "done" if rc == 0 else "failed"
    finally:
        try:
            os.remove(lk)
        except OSError:
            pass


# --------------------------------------------------------------------------- Schleife
class Stop(BaseException):
    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=4.0)
    ap.add_argument("--smoke-only", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-idle-min", type=float, default=20)
    ap.add_argument("--only", default="", help="kommagetrennte Einheitsarten (Tests)")
    a = ap.parse_args()

    def on_term(*_):
        raise Stop()
    signal.signal(signal.SIGTERM, on_term)

    t0 = time.time()
    deadline = t0 + a.hours * 3600 - 240
    log(f"Worker {os.environ.get('SLURM_JOB_ID', 'lokal')} auf {FT.socket.gethostname()}, "
        f"Commit {str(commit())[:10]}, Limit {a.hours} h")
    if FT.git_info().get("dirty"):
        log("Arbeitsbaum nicht sauber -- Abbruch"); return 1
    if a.device.startswith("cuda"):
        import torch
        if not torch.cuda.is_available():
            log("keine GPU sichtbar -- Abbruch"); return 1
        log(f"GPU {torch.cuda.get_device_name(0)}")
    if not a.only and not smoke_gate():
        log("Smoke-Gate nicht bestanden -- kein Lauf wird gestartet"); return 1
    if a.smoke_only:
        return 0

    only = set(filter(None, a.only.split(",")))
    failed, idle = 0, 0.0
    try:
        while True:
            started = False
            waiting = False
            for u in units():
                if only and u["kind"] not in only:
                    continue
                if done(u):
                    continue
                clear_stale(u["result"])
                if lock_path(u["result"]).exists():
                    continue
                ok, blocked = ready(u)
                if not ok:
                    waiting |= blocked
                    continue
                if time.time() + 60 * u["est"] * 1.5 > deadline:
                    continue                # passt nicht mehr ins Limit -- vielleicht etwas Kleineres
                st = execute(u, a.device)
                if st == "failed":
                    failed += 1
                if st in ("done", "failed"):
                    started = True
                    idle = 0.0
                    break                   # von vorn: Prioritaeten neu auswerten
            if started:
                continue
            if waiting and idle < a.max_idle_min * 60 and time.time() + 300 < deadline:
                time.sleep(60); idle += 60
                continue
            break
    except Stop:
        log("SIGTERM -- Zeitlimit naht, laufender Lauf abgebrochen (kein Ergebnis geschrieben)")
    rest = [u for u in units() if not (a.only and u["kind"] not in only) and not done(u)]
    log(f"Worker endet: {len(rest)} Einheiten offen, {failed} fehlgeschlagen, "
        f"{(time.time() - t0) / 60:.0f} min")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
