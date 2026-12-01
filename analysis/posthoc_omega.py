"""Gelernte Oszillatorparameter der finalen Checkpoints -- POST HOC, deskriptiv.

Nicht Teil von ``FINAL_PROTOKOLL.md`` oder ``FINAL_PROTOKOLL_ERWEITERUNG.md``; erst nach dem
Lesen der Ergebnisse (30.09.2026) geschrieben, damit Paper und Diskussion die Frage
"schwingen die Oszillatoren ueberhaupt?" mit Zahlen beantworten koennen. Waehlt nichts aus
und veraendert nichts; liest nur die Checkpoints.

Je Checkpoint (Zellen mit Rueckstellkraft und zum Vergleich ``inertia``, das omega nicht
benutzt und deshalb auf dem Startwert bleibt): Median und Maximum von omega, Median von
gamma und zeta = gamma/omega, dazu Zyklen je Unroll omega*T/(2*pi) (Median und Maximum
ueber die Knoten; T = 8 fuer MultiStage/Bottleneck, 49 fuer Patch-HORN).

Laeuft dort, wo die Checkpoints liegen (Cluster), CPU genuegt:

    HORN_CHECKPOINTS=<scratch>/horn-checkpoints python analysis/posthoc_omega.py > omega.csv
"""
from __future__ import annotations

import csv
import glob
import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from final_train import load_checkpoint  # noqa: E402
from train import collect_intrinsics  # noqa: E402

KEYS = ("ms_dho", "bn_dho", "pt_dho", "ms_inertia", "bn_inertia", "pt_inertia")


def unroll_steps(key: str, kw: dict) -> int:
    if key.startswith("pt_"):
        return (kw["image_size"] // kw["patch_size"]) ** 2
    return int(kw.get("steps", 8))


def main() -> int:
    ck_dir = Path(os.environ["HORN_CHECKPOINTS"]) / "final"
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["model_key", "dataset", "seed", "T", "omega_median", "omega_max",
                  "gamma_median", "zeta_median", "cycles_median", "cycles_max"])
    for key in KEYS:
        files = sorted(glob.glob(str(ck_dir / f"final_{key}_*_s[1-5].pt")))
        if not files:
            print(f"keine Checkpoints fuer {key}", file=sys.stderr)
            return 1
        for f in files:
            model, ck = load_checkpoint(Path(f))
            _, full = collect_intrinsics(model)
            om = np.concatenate([np.asarray(m["omega"]) for m in full])
            ga = np.concatenate([np.asarray(m["gamma"]) for m in full])
            T = unroll_steps(key, ck["model_kwargs"])
            cyc = om * T / (2 * math.pi)
            out.writerow([key, ck["dataset"], ck["seed"], T,
                          f"{np.median(om):.4f}", f"{om.max():.4f}", f"{np.median(ga):.4f}",
                          f"{np.median(ga / om):.3f}", f"{np.median(cyc):.3f}", f"{cyc.max():.3f}"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
