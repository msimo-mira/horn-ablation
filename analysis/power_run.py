"""Exploratives Mini-Protokoll ``power-1``: Patch-HORN mit ``power``-Readout auf MedMNIST.

Frage und Auswertung: ``POWER_PROTOKOLL.md``.  Zwei neue Modelle, ``pt_dho_power`` und
``pt_inertia_power``: Patch-HORN genau wie in der Erweiterung (``final_protocol._PT``), nur
``readout="power"``.  Training, Checkpoint-Regel, LR-Gitter und LR-Regel sind die der
Erweiterung; die Laeufe nutzen ``final_train`` unveraendert.

``final_protocol.py`` wird **nicht** geaendert.  Die beiden Modelle werden nur in diesem
Prozess in ``FP.ALL_MODELS`` eingetragen, und ``FP.protocol_for`` liefert fuer sie Version
``power-1`` mit eigenem Hash.  So vermischen sie sich nie mit ``bvm2027-ext-1``.

    python analysis/power_run.py hash
    python analysis/power_run.py lines hp > configs/power/hp.txt
    python analysis/power_run.py lines main > configs/power/main.txt
    python analysis/power_run.py hp pt_dho_power 0.1          # ein Suchlauf (PathMNIST, Seed 0)
    python analysis/power_run.py main pt_dho_power dermamnist 1
    python analysis/power_run.py status
    python analysis/power_run.py smoke                        # 1 Epoche, Teilmenge, eigener Ordner
"""
from __future__ import annotations

import hashlib, json, math, os, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import final_protocol as FP  # noqa: E402
import final_train as FT  # noqa: E402
from paths import CHECKPOINTS, RESULTS  # noqa: E402

VERSION = "power-1"
CELLS = ("dho", "inertia")
MODELS = {f"pt_{c}_power": dict(arch="horn", model=dict(FP._PT, cell=c, readout="power"),
                                lr_grid=FP.LR_GRID_COMPACT, label=f"Patch-HORN {c} (power)",
                                role=f"Patch-Sequenz, power-Readout: {FP._ROLE[c]}",
                                priority="X", wave=6, family="patch_power", reference=f"pt_{c}")
          for c in CELLS}
DATASETS = FP.ALL_DATASETS
COMPARISONS = [
    ("pt_dho_power", "pt_dho", "Readout-Effekt dho"),
    ("pt_inertia_power", "pt_inertia", "Readout-Effekt inertia"),
    (("pt_dho_power", "pt_inertia_power"), ("pt_dho", "pt_inertia"),
     "Aendert der Readout den Beitrag der Rueckstellkraft? (Differenz der Differenzen)"),
    ("pt_dho_power", "pt_inertia_power", "Rueckstellkraft mit power-Readout"),
]
DIRS = {k: RESULTS / "power" / k for k in ("hp", "main", "frozen", "smoke")}
CKPT = CHECKPOINTS / "power"


def protocol_dict() -> dict:
    return dict(version=VERSION, based_on=FP.EXT_VERSION, based_on_sha256=EXT_SHA256,
                models={k: {kk: v[kk] for kk in ("arch", "model", "lr_grid")} for k, v in MODELS.items()},
                datasets=DATASETS, dev_dataset=FP.DEV_DATASET, dev_seed=FP.DEV_SEED, seeds=FP.SEEDS,
                train=FP.TRAIN, checkpoint_rule=FP.CHECKPOINT_RULE, lr_selection=FP.LR_SELECTION,
                comparisons=COMPARISONS, status="explorativ, nach Kenntnis von ext-1 und seq-1 beschlossen")


def sha256() -> str:
    return hashlib.sha256(json.dumps(protocol_dict(), sort_keys=True, default=list).encode()).hexdigest()


# Hash der Erweiterung, bevor hier etwas eingetragen wird (danach wuerde ext_protocol_sha256()
# die neuen Modelle mitzaehlen).
EXT_SHA256 = FP.ext_protocol_sha256()
_orig_protocol_for = FP.protocol_for


def _protocol_for(model_key: str, dataset: str):
    if model_key in MODELS:
        return VERSION, sha256()
    return _orig_protocol_for(model_key, dataset)


FP.ALL_MODELS.update(MODELS)
FP.protocol_for = _protocol_for


def hp_tag(mk, lr):
    return f"powerhp_{mk}_{FP.DEV_DATASET}_lr{lr:g}_s{FP.DEV_SEED}"


def main_tag(mk, ds, seed):
    return f"power_{mk}_{ds}_s{seed}"


def freeze(mk: str) -> dict:
    """Wie ``final_jobs.freeze`` (Regel der Erweiterung), fuer die power-Modelle."""
    f = DIRS["frozen"] / f"{mk}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    rows = []
    for lr in MODELS[mk]["lr_grid"]:
        tag = hp_tag(mk, lr)
        st, r = FT.result_state(DIRS["hp"] / f"{tag}.json")
        if st != "complete":
            raise RuntimeError(f"HP-Lauf {tag} ist {st} -- LR wird nicht eingefroren")
        if r["protocol_sha256"] != sha256():
            raise RuntimeError(f"HP-Lauf {tag} stammt aus einem anderen Protokoll")
        b = r["best"]["val"] or {}
        rows.append(dict(lr=lr, tag=tag, run_id=r["run_id"], best_epoch=r["best"]["epoch"],
                         val_macro_auroc=b.get("macro_auroc", float("nan")),
                         val_accuracy=b.get("accuracy", float("nan")),
                         diverged=r["training"]["diverged"]))
    ok = [r for r in rows if not r["diverged"] and math.isfinite(r["val_macro_auroc"])]
    if not ok:
        raise RuntimeError(f"{mk}: alle LRs divergiert")
    best = sorted(ok, key=lambda r: (-r["val_macro_auroc"], -r["val_accuracy"], r["lr"]))[0]
    grid = MODELS[mk]["lr_grid"]
    obj = dict(model_key=mk, lr=best["lr"], selected_tag=best["tag"], grid=rows, rule=FP.LR_SELECTION,
               at_grid_edge=best["lr"] in (min(grid), max(grid)), protocol_version=VERSION,
               protocol_sha256=sha256(), created_utc=FT.utc_now(), slurm_job=os.environ.get("SLURM_JOB_ID"))
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f"{f.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    try:
        os.link(tmp, f)                              # exklusiv: parallele Tasks schreiben nicht doppelt
    except FileExistsError:
        pass
    finally:
        tmp.unlink()
    return json.loads(f.read_text(encoding="utf-8"))


def lines(kind: str) -> list[str]:
    if kind == "hp":
        return [f"hp {mk} {lr:g}" for mk in MODELS for lr in MODELS[mk]["lr_grid"]]
    return [f"main {mk} {ds} {s}" for mk in MODELS for ds in DATASETS for s in FP.SEEDS]


def run(argv: list[str]) -> int:
    kind = argv[0]
    if kind == "hp":
        mk, lr = argv[1], float(argv[2])
        spec = FT.RunSpec(tag=hp_tag(mk, lr), kind="hp", model_key=mk, dataset=FP.DEV_DATASET,
                          seed=FP.DEV_SEED, lr=lr, out_dir=DIRS["hp"],
                          lr_source=dict(rule="Suchlauf", grid=list(MODELS[mk]["lr_grid"])))
    elif kind == "main":
        mk, ds, seed = argv[1], argv[2], int(argv[3])
        if seed not in FP.SEEDS or ds not in DATASETS:
            raise SystemExit("Seed oder Datensatz nicht im Protokoll")
        fz = freeze(mk)
        spec = FT.RunSpec(tag=main_tag(mk, ds, seed), kind="final", model_key=mk, dataset=ds,
                          seed=seed, lr=fz["lr"], out_dir=DIRS["main"], ckpt_dir=CKPT,
                          lr_source=dict(frozen=f"{mk}.json", selected_tag=fz["selected_tag"],
                                         at_grid_edge=fz["at_grid_edge"]))
    else:
        raise SystemExit(f"unbekannt: {kind}")
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    return 0 if FT.run_one(spec, device=dev) in ("done", "skipped") else 1


def smoke() -> int:
    """Eine Epoche auf einer Teilmenge, beide Modelle, ohne Sauberkeitspflicht, immer auf der CPU."""
    dev = "cpu"
    bad = 0
    for mk in MODELS:
        spec = FT.RunSpec(tag=f"smoke_{mk}", kind="smoke", model_key=mk, dataset="bloodmnist", seed=1,
                          lr=0.01, out_dir=DIRS["smoke"], epochs=1, limit=512)
        bad += FT.run_one(spec, device=dev, allow_dirty=True) not in ("done", "skipped")
    return bad


def status() -> int:
    open_ = 0
    for kind in ("hp", "main"):
        for line in lines(kind):
            a = line.split()
            tag = hp_tag(a[1], float(a[2])) if kind == "hp" else main_tag(a[1], a[2], int(a[3]))
            st, _ = FT.result_state(DIRS[kind] / f"{tag}.json")
            open_ += st != "complete"
            if st != "complete":
                print(f"  {st:10} {tag}")
    print(f"{open_} von {len(lines('hp')) + len(lines('main'))} nicht fertig")
    return open_


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a or a[0] == "hash":
        print(f"{VERSION}  SHA-256 {sha256()}  (basiert auf {FP.EXT_VERSION} {EXT_SHA256[:12]}...)")
    elif a[0] == "lines":
        print("\n".join(lines(a[1])))
    elif a[0] == "status":
        raise SystemExit(1 if status() else 0)
    elif a[0] == "smoke":
        raise SystemExit(smoke())
    else:
        raise SystemExit(run(a))
