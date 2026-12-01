# Finale Konfiguration — BVM 2027

> Erzeugt von `analysis/final_configs.py`. Protokoll `bvm2027-final-1`, SHA-256 `6a3b5e94c1398139…`. Maschinenlesbar: [`analysis/final/final_configs.json`](analysis/final/final_configs.json).

## Modelle

| Schlüssel | Modell | Zweck | Priorität | Konfiguration | LR-Gitter |
|---|---|---|---|---|---|
| `ms_dho` | MultiStage DHO | primaeres HORN | A (Welle 1) | `multistage`: width=12, stages=3, stage_steps=(8, 0, 0), coupling=separable, alloc_unused_stages=False, cell=dho | 0.003, 0.01, 0.03, 0.1, 0.3 |
| `ms_inertia` | MultiStage Inertia | Kontrolle: 2. Ordnung ohne Rueckstellkraft | A (Welle 1) | `multistage`: width=12, stages=3, stage_steps=(8, 0, 0), coupling=separable, alloc_unused_stages=False, cell=inertia | 0.003, 0.01, 0.03, 0.1, 0.3 |
| `ms_leaky` | MultiStage Leaky | Kontrolle: 1. Ordnung mit Leck | A (Welle 1) | `multistage`: width=12, stages=3, stage_steps=(8, 0, 0), coupling=separable, alloc_unused_stages=False, cell=leaky | 0.003, 0.01, 0.03, 0.1, 0.3 |
| `ms_residual` | MultiStage Residual | Kontrolle: 1. Ordnung ohne Leck | A (Welle 2) | `multistage`: width=12, stages=3, stage_steps=(8, 0, 0), coupling=separable, alloc_unused_stages=False, cell=residual | 0.003, 0.01, 0.03, 0.1, 0.3 |
| `tinycnn12` | TinyCNN-12 | CNN, ungefaehr parametergleich | A (Welle 1) | `tinycnn`: width=12, stages=3, blocks_per_stage=1 | 0.003, 0.01, 0.03, 0.1, 0.3 |
| `tinycnn14` | TinyCNN-14 | CNN, oberer Stuetzpunkt | A (Welle 2) | `tinycnn`: width=14, stages=3, blocks_per_stage=1 | 0.003, 0.01, 0.03, 0.1, 0.3 |
| `resnet20w4` | ResNet-20 (w=4) | kompakte Residual-Baseline | A (Welle 3) | `resnet`: depth=20, width=4 | 0.003, 0.01, 0.03, 0.1, 0.3 |
| `resnet18` | ResNet-18 | grosse Kontextreferenz, NICHT parametergleich | B (Welle 4) | `resnet`: depth=18, width=64 | 0.0003, 0.001, 0.003, 0.01 |

## Parameter, Zustand und Rechenaufwand je Bild

Parameter: allokiert / mit Gradient ≠ 0 nach einem echten Trainingsbatch. **Conv/Linear-MACs** zählen nur Faltungen und lineare Schichten (jeder Aufruf, also auch die 8 Oszillatorschritte). **Elementweise Ausgaben** ist die Summe der Ausgabeelemente aller übrigen Tensoroperationen (Zustandsupdate, Normalisierung, Aktivierung, Pooling) — eine grobe Größe, keine FLOPs. Beide Zahlen sind **kein** vollständiges Maß des Rechenaufwands; maßgeblich sind die gemessenen Laufzeiten (`final_bench.py`).

### bloodmnist

| Modell | Parameter | gradientenaktiv | ohne Gradient | Zustand je Bild | Conv/Linear-MACs | profilierte FLOPs | elementweise Ausgaben |
|---|---:|---:|---|---:|---:|---:|---:|
| MultiStage DHO | 14.156 | 14.156 | — | 18.816 | 2.85 M | 5.70 M | 1.09 M |
| MultiStage Inertia | 14.156 | 14.144 | omega_raw | 18.816 | 2.85 M | 5.70 M | 0.87 M |
| MultiStage Leaky | 14.156 | 14.144 | omega_raw | 9.408 | 2.85 M | 5.70 M | 0.72 M |
| MultiStage Residual | 14.156 | 14.132 | omega_raw, gamma_raw | 9.408 | 2.85 M | 5.70 M | 0.64 M |
| TinyCNN-12 | 13.844 | 13.844 | — | — | 1.27 M | 2.54 M | 0.04 M |
| TinyCNN-14 | 18.670 | 18.670 | — | — | 1.68 M | 3.36 M | 0.05 M |
| ResNet-20 (w=4) | 17.500 | 17.500 | — | — | 2.02 M | 4.03 M | 0.09 M |
| ResNet-18 | 11.172.936 | 11.172.936 | — | — | 456.70 M | 913.41 M | 1.11 M |

### pathmnist

| Modell | Parameter | gradientenaktiv | ohne Gradient | Zustand je Bild | Conv/Linear-MACs | profilierte FLOPs | elementweise Ausgaben |
|---|---:|---:|---|---:|---:|---:|---:|
| MultiStage DHO | 14.205 | 14.205 | — | 18.816 | 2.85 M | 5.70 M | 1.09 M |
| MultiStage Inertia | 14.205 | 14.193 | omega_raw | 18.816 | 2.85 M | 5.70 M | 0.87 M |
| MultiStage Leaky | 14.205 | 14.193 | omega_raw | 9.408 | 2.85 M | 5.70 M | 0.72 M |
| MultiStage Residual | 14.205 | 14.181 | omega_raw, gamma_raw | 9.408 | 2.85 M | 5.70 M | 0.64 M |
| TinyCNN-12 | 13.893 | 13.893 | — | — | 1.27 M | 2.54 M | 0.04 M |
| TinyCNN-14 | 18.727 | 18.727 | — | — | 1.68 M | 3.36 M | 0.05 M |
| ResNet-20 (w=4) | 17.517 | 17.517 | — | — | 2.02 M | 4.03 M | 0.09 M |
| ResNet-18 | 11.173.449 | 11.173.449 | — | — | 456.70 M | 913.41 M | 1.11 M |

### organamnist

| Modell | Parameter | gradientenaktiv | ohne Gradient | Zustand je Bild | Conv/Linear-MACs | profilierte FLOPs | elementweise Ausgaben |
|---|---:|---:|---|---:|---:|---:|---:|
| MultiStage DHO | 14.087 | 14.087 | — | 18.816 | 2.68 M | 5.36 M | 1.09 M |
| MultiStage Inertia | 14.087 | 14.075 | omega_raw | 18.816 | 2.68 M | 5.36 M | 0.87 M |
| MultiStage Leaky | 14.087 | 14.075 | omega_raw | 9.408 | 2.68 M | 5.36 M | 0.72 M |
| MultiStage Residual | 14.087 | 14.063 | omega_raw, gamma_raw | 9.408 | 2.68 M | 5.36 M | 0.64 M |
| TinyCNN-12 | 13.775 | 13.775 | — | — | 1.10 M | 2.20 M | 0.04 M |
| TinyCNN-14 | 18.589 | 18.589 | — | — | 1.48 M | 2.96 M | 0.05 M |
| ResNet-20 (w=4) | 17.479 | 17.479 | — | — | 1.96 M | 3.92 M | 0.09 M |
| ResNet-18 | 11.173.323 | 11.173.323 | — | — | 455.80 M | 911.60 M | 1.11 M |

## Zustandsupdates der mechanistischen Leiter

Alle vier Varianten sind **dieselbe** MultiStage-Architektur (Conv-Stem, 8 Oszillatorschritte auf der ersten Stufe, separable Kopplung K, GroupNorm+SiLU), nur die Zelle wechselt. Allokierte Parameter und Conv/Linear-MACs sind identisch; **nicht** identisch sind der Zustandsspeicher (2 gegen 1 Variable je Knoten und Ort) und die elementweisen Operationen je Schritt. Deshalb heißt es im Paper „identische Conv/Linear-MACs“, nicht „gleicher Rechenaufwand“.

| Zelle | Zustandsupdate je Schritt | Zustandsvariablen | ungenutzte Intrinsics |
|---|---|---:|---|
| `dho` | `y <- e^(-2γh)·y + h·(α·tanh(u + g·K(y)) − ω²·x);  x <- x + h·y` | 2 | keine |
| `inertia` | `y <- e^(-2γh)·y + h·α·tanh(u + g·K(y));  x <- x + h·y` | 2 | omega_raw |
| `leaky` | `x <- (1 − 2γh)·x + h·α·tanh(u + g·K(x))` | 1 | omega_raw |
| `residual` | `x <- x + h·α·tanh(u + g·K(x))` | 1 | omega_raw, gamma_raw |

u: Stem-Merkmale (in jedem Schritt eingespeist), g = C^(-1/2), h = 1. Ungenutzte Intrinsics bekommen keinen Gradienten; sie sind im Parameterbudget enthalten (12 bzw. 24 von rund 14.200 Parametern, < 0,2 %).
