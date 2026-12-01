"""B2 -- Zustandsnorm und Participation Ratio auf den finalen Checkpoints.

Vorab festgelegt (``FINAL_PROTOKOLL.md``, Abschnitt B2), bevor ein finaler
Checkpoint existiert:

* Modelle: ``ms_dho``, ``ms_inertia``, ``ms_leaky`` (dazu ``ms_residual`` als
  Zusatz), dieselbe MultiStage-Architektur, alle drei Datensaetze, Seeds 1-5.
* Checkpoint: der beste nach Validierungs-Macro-AUROC (``final_<model>_<ds>_s<seed>.pt``).
* Bilder: die ersten 2.000 Bilder des offiziellen Testsplits in Dateireihenfolge
  (Index 0-1999), keine Auswahl.
* Schicht: Oszillatorblock der Stufe 0, Readout-Variable x_t (``dho``/``inertia``:
  Position; ``leaky``/``residual``: der einzige Zustand), t = 1..8, float32, eval.
* ``rms_t`` = sqrt(Mittel von x_t^2 ueber Bilder, Kanaele, Hoehe, Breite).
* ``growth`` = rms_8 / rms_1  (x_0 = 0, deshalb ab dem ersten Schritt).
* ``pr_cov`` (primaer): Eigenwerte der 12x12-Kanal-Kovarianz von x_8 ueber alle
  (Bild, Ort)-Paare, PR = (Summe lambda)^2 / Summe lambda^2, Wertebereich 1..12.
* ``pr_var`` (zum Vergleich mit E18): dieselbe Formel mit den Kanalvarianzen statt
  der Eigenwerte.
* ``abs_max`` = max |x_t|.

Auswertung: Mittelwert, Standardabweichung, gepaarte Seed-Differenzen mit 95-%-KI
fuer ``dho - inertia``, ``inertia - leaky``, ``dho - leaky``.

    python analysis/final_statenorm.py
"""
from __future__ import annotations

import json, sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import final_protocol as FP  # noqa: E402
import final_train as FT  # noqa: E402
from paths import CHECKPOINTS, RESULTS  # noqa: E402
from stats import T975  # noqa: E402
from train import load_dataset  # noqa: E402

CELLS = ("ms_dho", "ms_inertia", "ms_leaky", "ms_residual")
N_IMAGES = 2000
PAIRS = (("ms_dho", "ms_inertia"), ("ms_inertia", "ms_leaky"), ("ms_dho", "ms_leaky"))
OUT = FP.result_dirs(RESULTS)["statenorm"]


@torch.no_grad()
def measure(model, x, bs=500):
    trajs = [model(x[i:i + bs], record=True)["trajectory"].float() for i in range(0, len(x), bs)]
    tr = torch.cat(trajs)                                   # (N, T, C, H, W)
    rms = tr.pow(2).mean(dim=(0, 2, 3, 4)).sqrt()
    last = tr[:, -1].permute(1, 0, 2, 3).reshape(tr.shape[2], -1)     # (C, N*H*W)
    cov = torch.cov(last.double())
    ev = torch.linalg.eigvalsh(cov).clamp(min=0)
    var = last.double().var(dim=1)
    return dict(rms=rms.tolist(), growth=float(rms[-1] / rms[0]),
                pr_cov=float(ev.sum() ** 2 / (ev.pow(2).sum() + 1e-30)),
                pr_var=float(var.sum() ** 2 / (var.pow(2).sum() + 1e-30)),
                abs_max=float(tr.abs().max()), n_channels=int(tr.shape[2]),
                n_images=int(len(x)), steps=int(tr.shape[1]))


def pairs_for(cells):
    """Vergleiche je Architekturpraefix (ms_, pt_, bn_): dho-inertia, inertia-leaky, dho-leaky."""
    pre = sorted({c.split('_')[0] for c in cells})
    return tuple((f"{p}_{a}", f"{p}_{b}") for p in pre for a, b in
                 (("dho", "inertia"), ("inertia", "leaky"), ("dho", "leaky")))


def main(device="cuda" if torch.cuda.is_available() else "cpu", cells=CELLS, datasets=None, label="v1"):
    """v1: MultiStage auf den drei Datensaetzen. label='ext': alle drei Architekturen auf
    allen acht Datensaetzen (Erweiterung), Ausgabe in statenorm/ext/."""
    datasets = datasets or FP.DATASETS
    pairs = PAIRS if label == "v1" else pairs_for(cells)
    out = OUT if label == "v1" else OUT / "ext"
    ck = Path(CHECKPOINTS) / "final"
    rows, missing = [], []
    for ds_name in datasets:
        ds = load_dataset(ds_name, device)
        x = ds["xte"][:N_IMAGES]
        for key in cells:
            for s in FP.SEEDS:
                tag = FP.final_tag(key, ds_name, s)
                p = ck / f"{tag}.pt"
                if not p.exists():
                    missing.append(tag); continue
                model, meta = FT.load_checkpoint(p, device)
                r = dict(tag=tag, model_key=key, dataset=ds_name, seed=s,
                         checkpoint_sha256=FT.sha256_file(p), best_epoch=meta["best_epoch"],
                         **measure(model, x))
                rows.append(r)
                print(f"  {ds_name:12} {key:12} s{s}  growth {r['growth']:7.2f}  "
                      f"PR_cov {r['pr_cov']:5.2f}  PR_var {r['pr_var']:5.2f}", flush=True)
        del ds
    summary = {}
    for ds_name in datasets:
        by = {(r["model_key"], r["seed"]): r for r in rows if r["dataset"] == ds_name}
        for key in cells:
            vals = [by[(key, s)] for s in FP.SEEDS if (key, s) in by]
            for m in ("growth", "pr_cov", "pr_var"):
                v = np.array([r[m] for r in vals])
                if len(v):
                    summary[f"{ds_name}/{key}/{m}"] = dict(mean=float(v.mean()),
                                                           sd=float(v.std(ddof=1)) if len(v) > 1 else None,
                                                           n=len(v))
        for a, b in pairs:
            seeds = [s for s in FP.SEEDS if (a, s) in by and (b, s) in by]
            for m in ("growth", "pr_cov", "pr_var"):
                d = np.array([by[(a, s)][m] - by[(b, s)][m] for s in seeds])
                if len(d) >= 2:
                    se = d.std(ddof=1) / np.sqrt(len(d)); t = T975[len(d)]
                    summary[f"{ds_name}/{a}-{b}/{m}"] = dict(mean=float(d.mean()), lo=float(d.mean() - t * se),
                                                             hi=float(d.mean() + t * se), n=len(d),
                                                             per_seed=d.tolist())
    FT.atomic_write_json(out / f"statenorm_{FT.utc_now().replace(':', '')}.json",
                         dict(schema_version=FP.SCHEMA_VERSION, status="complete",
                              protocol_sha256=FP.protocol_sha256() if label == "v1" else FP.ext_protocol_sha256(),
                              created_utc=FT.utc_now(), label=label, definitions=__doc__, n_images=N_IMAGES, rows=rows,
                              summary=summary, missing=missing,
                              environment=FT.environment(device)))
    print(f"\n{len(rows)} Checkpoints ausgewertet, {len(missing)} fehlen")
    return 0 if not missing else 1


if __name__ == "__main__":
    raise SystemExit(main())
