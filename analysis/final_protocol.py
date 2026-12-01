"""Eingefrorenes Protokoll der finalen Experimentrunde (BVM 2027).

Diese Datei ist die **einzige** Stelle, an der Architekturen, Trainingsprotokoll,
Checkpoint-Regel, Suchgitter und Vergleiche der finalen Runde stehen.  Jeder finale
Lauf speichert den SHA-256 dieser Festlegungen (``protocol_sha256``); die Auswertung
prueft, dass alle Laeufe unter demselben Protokoll entstanden sind.

Lesbare Fassung, Begruendungen und Abweichungen: ``FINAL_PROTOKOLL.md``.

Aenderungen nach Beginn der finalen Laeufe sind nicht vorgesehen.  Wird doch etwas
geaendert, muss ``PROTOCOL_VERSION`` hochgezaehlt werden -- dann bekommen die neuen
Laeufe einen anderen Hash, und die Auswertung mischt sie nicht mit den alten.
"""
from __future__ import annotations

import hashlib, json
from pathlib import Path

SCHEMA_VERSION = "horn-final-result-1"      # Aufbau der Ergebnis-JSONs
PROTOCOL_VERSION = "bvm2027-final-1"        # Inhalt dieses Protokolls

# --------------------------------------------------------------------------- Daten
DATASETS = ("bloodmnist", "pathmnist", "organamnist")
DEV_DATASET = "pathmnist"       # nur hier wird die Learning Rate gesucht
DEV_SEED = 0                    # eigener Seed, damit kein finaler Lauf die Suche wiederholt
SEEDS = (1, 2, 3, 4, 5)

# --------------------------------------------------------------------------- Training
# Identisch fuer alle Modelle.  Uebernommen aus dem bisherigen Geruest (train.run),
# damit die finalen Laeufe mit E1-E31 vergleichbar bleiben.
TRAIN = dict(
    epochs=40,
    batch_size=512,
    optimizer="AdamW",
    weight_decay=1e-4,
    schedule="linear warmup (5 % der Schritte) + cosine auf 0, je Optimierer-Schritt",
    warmup_frac=0.05,
    grad_clip=1.0,
    amp=True,
    amp_dtype="bfloat16",       # autocast nur im Training; Evaluation in float32
    eval_dtype="float32",
    eval_batch_size=1024,
    augment="none",             # keine Augmentierung -- Val/Test ohnehin nie
    loss="cross_entropy",
)

# Checkpoint-Auswahl: VOR den finalen Laeufen festgelegt.
CHECKPOINT_RULE = dict(
    metric="val_macro_auroc",
    mode="max",
    tie_break="fruehere Epoche (strikt groesser ersetzt)",
)

# Early-AULC (Paper-Plan, primaerer Endpunkt 1): Mittel der Validierungs-AUROC ueber
# die Epochen 1..20 -- nur deskriptiv, keine Auswahlgroesse.
EARLY_AULC_EPOCHS = 20

# --------------------------------------------------------------------------- Suche
# Kompakte Modelle: das vorgegebene Gitter {0,01; 0,03; 0,1; 0,3} plus 0,003 am
# unteren Rand (Regel "Gitterraender pruefen"; ResNet-20 und TinyCNN lagen in
# frueheren Suchen teils am Rand).  ResNet-18: {0,001; 0,003; 0,01} plus 0,0003,
# weil PathMNIST bisher am unteren Rand (0,001) lag.
LR_GRID_COMPACT = (0.003, 0.01, 0.03, 0.1, 0.3)
LR_GRID_RESNET18 = (0.0003, 0.001, 0.003, 0.01)
LR_SELECTION = dict(
    dataset=DEV_DATASET, seed=DEV_SEED,
    metric="Validierungs-Macro-AUROC am besten Checkpoint (CHECKPOINT_RULE)",
    tie_break=["hoehere Validierungs-Accuracy an diesem Checkpoint", "kleinere LR"],
    test_set="wird in der Suche weder geladen noch ausgewertet",
    edge_rule="liegt die gewaehlte LR am Gitterrand, wird das vermerkt (at_grid_edge), "
              "aber nicht nachgesucht",
)

# --------------------------------------------------------------------------- Modelle
_MS = dict(width=12, stages=3, stage_steps=(8, 0, 0), coupling="separable",
           alloc_unused_stages=False)

MODELS = {
    # A: primaeres HORN
    "ms_dho":      dict(arch="multistage", model=dict(_MS, cell="dho"), lr_grid=LR_GRID_COMPACT,
                        label="MultiStage DHO", role="primaeres HORN",
                        priority="A", wave=1),
    # B: mechanistische Kontrollen -- dieselbe Architektur, nur ``cell`` wechselt
    "ms_inertia":  dict(arch="multistage", model=dict(_MS, cell="inertia"), lr_grid=LR_GRID_COMPACT,
                        label="MultiStage Inertia", role="Kontrolle: 2. Ordnung ohne Rueckstellkraft",
                        priority="A", wave=1),
    "ms_leaky":    dict(arch="multistage", model=dict(_MS, cell="leaky"), lr_grid=LR_GRID_COMPACT,
                        label="MultiStage Leaky", role="Kontrolle: 1. Ordnung mit Leck",
                        priority="A", wave=1),
    "ms_residual": dict(arch="multistage", model=dict(_MS, cell="residual"), lr_grid=LR_GRID_COMPACT,
                        label="MultiStage Residual", role="Kontrolle: 1. Ordnung ohne Leck",
                        priority="A", wave=2),
    # C: konventionelle Baselines
    "tinycnn12":   dict(arch="tinycnn", model=dict(width=12, stages=3, blocks_per_stage=1),
                        lr_grid=LR_GRID_COMPACT, label="TinyCNN-12",
                        role="CNN, ungefaehr parametergleich", priority="A", wave=1),
    "tinycnn14":   dict(arch="tinycnn", model=dict(width=14, stages=3, blocks_per_stage=1),
                        lr_grid=LR_GRID_COMPACT, label="TinyCNN-14",
                        role="CNN, oberer Stuetzpunkt", priority="A", wave=2),
    # Breite 4 allein nach Parameterzahl: 17,5k (+24 %) gegen 10,0k (-30 %) bei Breite 3
    "resnet20w4":  dict(arch="resnet", model=dict(depth=20, width=4), lr_grid=LR_GRID_COMPACT,
                        label="ResNet-20 (w=4)", role="kompakte Residual-Baseline",
                        priority="A", wave=3),
    "resnet18":    dict(arch="resnet", model=dict(depth=18, width=64), lr_grid=LR_GRID_RESNET18,
                        label="ResNet-18", role="grosse Kontextreferenz, NICHT parametergleich",
                        priority="B", wave=4),
}
HORN_ARCHS = ("horn", "bottleneck", "multistage")

# --------------------------------------------------------------------------- Vergleiche
COMPARISONS = [
    ("ms_dho", "ms_inertia", "Rueckstellkraft innerhalb der 2. Ordnung"),
    ("ms_inertia", "ms_leaky", "zweite Zustandsvariable ohne Rueckstellkraft"),
    ("ms_leaky", "ms_residual", "das Leck"),
    ("ms_dho", "tinycnn12", "externer Vergleich, ungefaehr parametergleich"),
    ("ms_dho", "tinycnn14", "oberer CNN-Stuetzpunkt"),
    ("ms_dho", "resnet20w4", "kompakte Residualarchitektur"),
]
PRIMARY_METRIC = "macro_auroc"
METRICS = ("macro_auroc", "accuracy", "macro_f1", "balanced_accuracy", "nll")


# --------------------------------------------------------------------------- Tags
def hp_tag(model_key: str, lr: float) -> str:
    return f"finalhp_{model_key}_{DEV_DATASET}_lr{lr:g}_s{DEV_SEED}"


def final_tag(model_key: str, dataset: str, seed: int) -> str:
    return f"final_{model_key}_{dataset}_s{seed}"


def result_dirs(results_root: Path) -> dict:
    base = Path(results_root) / "final"
    return dict(base=base, hp=base / "hp", main=base / "main", frozen=base / "frozen",
                bench=base / "bench", statenorm=base / "statenorm", synth=base / "synth",
                smoke=base / "smoke")


def protocol_dict() -> dict:
    return dict(schema=SCHEMA_VERSION, protocol=PROTOCOL_VERSION, datasets=DATASETS,
                dev_dataset=DEV_DATASET, dev_seed=DEV_SEED, seeds=SEEDS, train=TRAIN,
                checkpoint_rule=CHECKPOINT_RULE, early_aulc_epochs=EARLY_AULC_EPOCHS,
                lr_selection=LR_SELECTION,
                models={k: {kk: v[kk] for kk in ("arch", "model", "lr_grid")}
                        for k, v in MODELS.items()})


def protocol_sha256() -> str:
    s = json.dumps(protocol_dict(), sort_keys=True, default=list)
    return hashlib.sha256(s.encode()).hexdigest()


# =========================================================================== Erweiterung
# Festgelegt am 29.09.2026, NACHDEM die v1-Matrix (oben) ausgewertet war -- deshalb ein
# eigenes, versioniertes Protokoll mit eigenem Hash.  v1 bleibt unveraendert
# (protocol_sha256() == 6a3b5e94...).  Begruendung, Hypothesen und Offenlegung:
# FINAL_PROTOKOLL_ERWEITERUNG.md.
V1_SHA256 = "6a3b5e94c13981394b0dd8275404e3c24024e9f9819cf9ff0b4d5e3674ad1c28"
EXT_VERSION = "bvm2027-ext-1"

# Kriterium: ResNet-18 unter eigenem Protokoll mit Test-Accuracy < 0,80 (E25, P1) --
# genau die fuenf "schweren" MedMNIST-Datensaetze aus E12/E19.
EXT_DATASETS = ("dermamnist", "octmnist", "retinamnist", "tissuemnist", "organsmnist")
ALL_DATASETS = DATASETS + EXT_DATASETS

# Architekturen unveraendert aus den explorativen Leitern uebernommen, KEINE neue Suche:
#   Patch-HORN = E17 / P1 (``ladder_*``, ``med_*``, ``hard_*``)
#   Bottleneck = CIFAR-Bottleneck-Leiter (``l4bn_*``)
_PT = dict(num_nodes=32, patch_size=4, num_conv_hidden_layers=1, group_norm_groups=8,
           intrinsics="hetero_trainable", param_mode="bounded", damping="implicit", readout="last")
_BN = dict(width=12, stages=3, steps=8, coupling="separable")
_ROLE = dict(dho="mit Rueckstellkraft", inertia="2. Ordnung ohne Rueckstellkraft",
             leaky="1. Ordnung mit Leck", residual="1. Ordnung ohne Leck")
EXT_MODELS = {}
for _c in ("dho", "inertia", "leaky", "residual"):
    EXT_MODELS[f"pt_{_c}"] = dict(arch="horn", model=dict(_PT, cell=_c), lr_grid=LR_GRID_COMPACT,
                                  label=f"Patch-HORN {_c}", role=f"Patch-Sequenz: {_ROLE[_c]}",
                                  priority="A", wave=5, family="patch")
for _c in ("dho", "inertia", "leaky", "residual"):
    EXT_MODELS[f"bn_{_c}"] = dict(arch="bottleneck", model=dict(_BN, cell=_c), lr_grid=LR_GRID_COMPACT,
                                  label=f"Bottleneck {_c}", role=f"Bottleneck: {_ROLE[_c]}",
                                  priority="A", wave=5, family="bottleneck")
ALL_MODELS = {**MODELS, **EXT_MODELS}

# Die drei Architekturen der Dosis-Wirkungs-Frage, je mit derselben Vier-Zellen-Leiter
ARCH_FAMILIES = (("patch", "pt"), ("bottleneck", "bn"), ("multistage", "ms"))
LADDER = (("dho", "inertia", "Rueckstellkraft"), ("inertia", "leaky", "zweite Zustandsvariable"),
          ("leaky", "residual", "Leck"), ("dho", "leaky", "2. gegen 1. Ordnung"))


def ext_protocol_dict() -> dict:
    return dict(extends=V1_SHA256, ext=EXT_VERSION, schema=SCHEMA_VERSION,
                datasets=ALL_DATASETS, ext_datasets=EXT_DATASETS, dev_dataset=DEV_DATASET,
                dev_seed=DEV_SEED, seeds=SEEDS, train=TRAIN, checkpoint_rule=CHECKPOINT_RULE,
                early_aulc_epochs=EARLY_AULC_EPOCHS, lr_selection=LR_SELECTION,
                models={k: {kk: v[kk] for kk in ("arch", "model", "lr_grid")}
                        for k, v in ALL_MODELS.items()})


def ext_protocol_sha256() -> str:
    s = json.dumps(ext_protocol_dict(), sort_keys=True, default=list)
    return hashlib.sha256(s.encode()).hexdigest()


def protocol_for(model_key: str, dataset: str):
    """(Version, SHA-256) des Protokolls, zu dem ein Lauf gehoert.

    v1 ist genau die eingefrorene Matrix (MODELS x DATASETS); alles andere -- neue
    Modelle oder neue Datensaetze -- gehoert zur Erweiterung.
    """
    if model_key in MODELS and dataset in DATASETS:
        return PROTOCOL_VERSION, protocol_sha256()
    return EXT_VERSION, ext_protocol_sha256()


if __name__ == "__main__":
    print(json.dumps(protocol_dict(), indent=1, default=list))
    print("protocol_sha256:", protocol_sha256())
    print("ext_protocol_sha256:", ext_protocol_sha256())
