"""Protokoll der Seed-Laeufe im Folgeprojekt Sequenzen (Sleep-EDF-20, PTB-XL).

Die **einzige** Stelle, an der Daten, Modelle, Training, LR-Regel, Seeds und Vergleiche der
Seed-Laeufe stehen.  Jeder Lauf speichert ``protocol_sha256()``; die Auswertung mischt keine
Laeufe aus verschiedenen Fassungen.  Lesbare Fassung und Begruendungen: ``SEQ_PROTOKOLL.md``.

Wird nach dem ersten Seed-Lauf etwas geaendert, muss ``PROTOCOL_VERSION`` hochgezaehlt
werden -- dann haben die neuen Laeufe einen anderen Hash.

    python analysis/seq_protocol.py              # Hash und Uebersicht
    python analysis/seq_protocol.py lines        # Jobliste der Seed-Laeufe (configs/seq/final.txt)
"""
from __future__ import annotations

import hashlib, json, sys

SCHEMA_VERSION = "horn-seq-result-1"
PROTOCOL_VERSION = "seq-1"

# --------------------------------------------------------------------------- Daten
DATASETS = {
    "sleepedf20": dict(file="sleepedf20.npz", file_md5="23c66ca1dcc6b7533f8b0c71201d9da0",
                       task="stage", primary="macro_f1",
                       secondary=("accuracy", "kappa", "macro_auroc", "nll")),
    "ptbxl_super": dict(file="ptbxl100.npz", file_md5="fc74176f79cd53674bf8f943cf792151",
                        task="super", primary="macro_auroc", secondary=("bce",)),
}
SEEDS = (1, 2, 3, 4, 5)
DEV_SEED = 0                       # nur LR-Suche; kein Seed-Lauf wiederholt einen Suchlauf

# --------------------------------------------------------------------------- Training
TRAIN = dict(epochs=30, batch_size=256, eval_batch_size=1024, optimizer="AdamW",
             weight_decay=1e-4, schedule="CosineAnnealingLR je Epoche", grad_clip=1.0,
             dtype="float32", drop_last=True, nodes=128, cuda_graph="HornSeq ja, CNN1D nein",
             cudnn_deterministic=True, cudnn_benchmark=False, augment="none",
             class_weights="none", gpu="RTX 3080 (Partition rtx3080)")
CHECKPOINT_RULE = dict(metric="Validierungswert der Primaermetrik", mode="max",
                       tie_break="fruehere Epoche (strikt groesser ersetzt)",
                       non_finite="zaehlt nie", test="einmal, am besten Checkpoint")

# --------------------------------------------------------------------------- Modelle
CELLS = ("dho", "inertia", "leaky", "residual")
READOUTS = ("last", "power")
MODELS = {f"{c}_{r}": dict(model=c, readout=r) for c in CELLS for r in READOUTS}
MODELS["cnn1d"] = dict(model="cnn1d", readout="last")   # readout wird fuer CNN1D ignoriert

# --------------------------------------------------------------------------- LR
LR_SEARCH = dict(phase="lr", seed=DEV_SEED, epochs=30, nodes=128,
                 jobfiles=("configs/seq/lr_v1.txt", "configs/seq/lr_v2.txt",
                           "configs/seq/lr_v3.txt"))
LR_SELECTION = dict(
    scope="je Datensatz x Modell x Readout",
    eligible="nur vollstaendig gelaufene Laeufe (status complete); divergierte scheiden aus",
    metric="Validierungswert der Primaermetrik am besten Checkpoint",
    tie_break="kleinere LR",
    edge_rule="gewaehlte LR = kleinste oder groesste gesuchte LR (auch divergierte zaehlen "
              "als gesucht) -> at_grid_edge vermerkt, nicht nachgesucht",
    completeness="jede Zeile der drei Joblisten muss ein Ergebnis haben (complete oder "
                 "diverged), sonst wird nicht eingefroren",
    fixed="01.10.2026, vor dem Lesen der Ergebnisse von lr_v3",
)

# --------------------------------------------------------------------------- Vergleiche
EQUIVALENCE = dict(delta=0.02, ci=0.90, rule="TOST, alpha 0,05: 90-%-Intervall der gepaarten "
                   "Differenz ganz in [-delta, +delta]")
CI = 0.95
COMPARISONS = [
    # (a, b, Rolle, Kennung)
    ("dho_power", "inertia_power", "Rueckstellkraft, power-Readout", "H1"),
    ("dho_last", "inertia_last", "Rueckstellkraft, last-Readout", "H1b"),
    ("dho_power", "cnn1d", "HORN gegen parametergleiche CNN1D", "H2"),
    ("dho_last", "cnn1d", "HORN (last) gegen CNN1D", "deskriptiv"),
    ("inertia_power", "leaky_power", "zweite Zustandsvariable, power", "deskriptiv"),
    ("leaky_power", "residual_power", "das Leck, power", "deskriptiv"),
    ("dho_power", "leaky_power", "2. Ordnung mit Rueckstellkraft gegen 1. Ordnung, power", "deskriptiv"),
    ("inertia_last", "leaky_last", "zweite Zustandsvariable, last", "deskriptiv"),
    ("leaky_last", "residual_last", "das Leck, last", "deskriptiv"),
    ("dho_last", "leaky_last", "2. Ordnung mit Rueckstellkraft gegen 1. Ordnung, last", "deskriptiv"),
] + [(f"{c}_power", f"{c}_last", f"Readout-Effekt {c}", "deskriptiv") for c in CELLS]
EEG_BANDS_HZ = {"delta": (0.5, 4.0), "theta": (4.0, 8.0), "alpha": (8.0, 12.0),
                "sigma": (12.0, 15.0)}
RESONANT_ZETA = 0.05


# --------------------------------------------------------------------------- Tags
def final_tag(dataset: str, model_key: str, seed: int) -> str:
    return f"seqfinal_{dataset}_{model_key}_s{seed}"


def frozen_name(dataset: str, model_key: str) -> str:
    return f"{dataset}_{model_key}.json"


def expected_runs():
    return [(ds, mk, s) for ds in DATASETS for mk in MODELS for s in SEEDS]


def job_lines():
    out = []
    for ds, mk, s in expected_runs():
        m = MODELS[mk]
        out.append(f"--protocol --dataset {ds} --model {m['model']} --readout {m['readout']} "
                   f"--seed {s}")
    return out


def protocol_dict() -> dict:
    return dict(schema=SCHEMA_VERSION, protocol=PROTOCOL_VERSION, datasets=DATASETS,
                seeds=SEEDS, dev_seed=DEV_SEED, train=TRAIN, checkpoint_rule=CHECKPOINT_RULE,
                models=MODELS, lr_search=LR_SEARCH, lr_selection=LR_SELECTION,
                equivalence=EQUIVALENCE, ci=CI, comparisons=COMPARISONS,
                eeg_bands_hz=EEG_BANDS_HZ, resonant_zeta=RESONANT_ZETA)


def protocol_sha256() -> str:
    s = json.dumps(protocol_dict(), sort_keys=True, default=list)
    return hashlib.sha256(s.encode()).hexdigest()


if __name__ == "__main__":
    if sys.argv[1:2] == ["lines"]:
        print(f"# Seed-Laeufe, Protokoll {PROTOCOL_VERSION} ({protocol_sha256()[:12]}), "
              f"erzeugt mit: python analysis/seq_protocol.py lines")
        print("\n".join(job_lines()))
    else:
        print(f"{PROTOCOL_VERSION}  SHA-256 {protocol_sha256()}")
        print(f"{len(expected_runs())} Seed-Laeufe: {len(DATASETS)} Datensaetze x "
              f"{len(MODELS)} Modelle x {len(SEEDS)} Seeds")
