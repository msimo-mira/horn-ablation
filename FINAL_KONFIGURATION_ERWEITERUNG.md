# Finale Konfiguration — BVM 2027

> Erzeugt von `analysis/final_configs.py --ext`. Protokoll `bvm2027-ext-1`, SHA-256 `fd4ce055667117e4…`. Maschinenlesbar: [`analysis/final/final_configs.json`](analysis/final/final_configs.json).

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
| `pt_dho` | Patch-HORN dho | Patch-Sequenz: mit Rueckstellkraft | A (Welle 5) | `horn`: num_nodes=32, patch_size=4, num_conv_hidden_layers=1, group_norm_groups=8, intrinsics=hetero_trainable, param_mode=bounded, damping=implicit, readout=last, cell=dho | 0.003, 0.01, 0.03, 0.1, 0.3 |
| `pt_inertia` | Patch-HORN inertia | Patch-Sequenz: 2. Ordnung ohne Rueckstellkraft | A (Welle 5) | `horn`: num_nodes=32, patch_size=4, num_conv_hidden_layers=1, group_norm_groups=8, intrinsics=hetero_trainable, param_mode=bounded, damping=implicit, readout=last, cell=inertia | 0.003, 0.01, 0.03, 0.1, 0.3 |
| `pt_leaky` | Patch-HORN leaky | Patch-Sequenz: 1. Ordnung mit Leck | A (Welle 5) | `horn`: num_nodes=32, patch_size=4, num_conv_hidden_layers=1, group_norm_groups=8, intrinsics=hetero_trainable, param_mode=bounded, damping=implicit, readout=last, cell=leaky | 0.003, 0.01, 0.03, 0.1, 0.3 |
| `pt_residual` | Patch-HORN residual | Patch-Sequenz: 1. Ordnung ohne Leck | A (Welle 5) | `horn`: num_nodes=32, patch_size=4, num_conv_hidden_layers=1, group_norm_groups=8, intrinsics=hetero_trainable, param_mode=bounded, damping=implicit, readout=last, cell=residual | 0.003, 0.01, 0.03, 0.1, 0.3 |
| `bn_dho` | Bottleneck dho | Bottleneck: mit Rueckstellkraft | A (Welle 5) | `bottleneck`: width=12, stages=3, steps=8, coupling=separable, cell=dho | 0.003, 0.01, 0.03, 0.1, 0.3 |
| `bn_inertia` | Bottleneck inertia | Bottleneck: 2. Ordnung ohne Rueckstellkraft | A (Welle 5) | `bottleneck`: width=12, stages=3, steps=8, coupling=separable, cell=inertia | 0.003, 0.01, 0.03, 0.1, 0.3 |
| `bn_leaky` | Bottleneck leaky | Bottleneck: 1. Ordnung mit Leck | A (Welle 5) | `bottleneck`: width=12, stages=3, steps=8, coupling=separable, cell=leaky | 0.003, 0.01, 0.03, 0.1, 0.3 |
| `bn_residual` | Bottleneck residual | Bottleneck: 1. Ordnung ohne Leck | A (Welle 5) | `bottleneck`: width=12, stages=3, steps=8, coupling=separable, cell=residual | 0.003, 0.01, 0.03, 0.1, 0.3 |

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
| Patch-HORN dho | 12.584 | 12.584 | — | 1.024 | 7.28 M | 15.88 M | 0.35 M |
| Patch-HORN inertia | 12.584 | 12.552 | omega_raw | 1.024 | 7.28 M | 15.88 M | 0.28 M |
| Patch-HORN leaky | 12.584 | 12.552 | omega_raw | 512 | 7.28 M | 15.88 M | 0.23 M |
| Patch-HORN residual | 12.584 | 12.520 | omega_raw, gamma_raw | 512 | 7.28 M | 15.88 M | 0.20 M |
| Bottleneck dho | 16.820 | 16.820 | — | 4.704 | 2.34 M | 4.69 M | 0.30 M |
| Bottleneck inertia | 16.820 | 16.772 | omega_raw | 4.704 | 2.34 M | 4.69 M | 0.25 M |
| Bottleneck leaky | 16.820 | 16.772 | omega_raw | 2.352 | 2.34 M | 4.69 M | 0.21 M |
| Bottleneck residual | 16.820 | 16.724 | omega_raw, gamma_raw | 2.352 | 2.34 M | 4.69 M | 0.19 M |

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
| Patch-HORN dho | 12.873 | 12.873 | — | 1.024 | 7.28 M | 15.89 M | 0.35 M |
| Patch-HORN inertia | 12.873 | 12.841 | omega_raw | 1.024 | 7.28 M | 15.89 M | 0.28 M |
| Patch-HORN leaky | 12.873 | 12.841 | omega_raw | 512 | 7.28 M | 15.89 M | 0.23 M |
| Patch-HORN residual | 12.873 | 12.809 | omega_raw, gamma_raw | 512 | 7.28 M | 15.89 M | 0.20 M |
| Bottleneck dho | 16.869 | 16.869 | — | 4.704 | 2.34 M | 4.69 M | 0.30 M |
| Bottleneck inertia | 16.869 | 16.821 | omega_raw | 4.704 | 2.34 M | 4.69 M | 0.25 M |
| Bottleneck leaky | 16.869 | 16.821 | omega_raw | 2.352 | 2.34 M | 4.69 M | 0.21 M |
| Bottleneck residual | 16.869 | 16.773 | omega_raw, gamma_raw | 2.352 | 2.34 M | 4.69 M | 0.19 M |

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
| Patch-HORN dho | 12.875 | 12.875 | — | 1.024 | 7.28 M | 15.00 M | 0.35 M |
| Patch-HORN inertia | 12.875 | 12.843 | omega_raw | 1.024 | 7.28 M | 15.00 M | 0.28 M |
| Patch-HORN leaky | 12.875 | 12.843 | omega_raw | 512 | 7.28 M | 15.00 M | 0.23 M |
| Patch-HORN residual | 12.875 | 12.811 | omega_raw, gamma_raw | 512 | 7.28 M | 15.00 M | 0.20 M |
| Bottleneck dho | 16.751 | 16.751 | — | 4.704 | 2.17 M | 4.35 M | 0.30 M |
| Bottleneck inertia | 16.751 | 16.703 | omega_raw | 4.704 | 2.17 M | 4.35 M | 0.25 M |
| Bottleneck leaky | 16.751 | 16.703 | omega_raw | 2.352 | 2.17 M | 4.35 M | 0.21 M |
| Bottleneck residual | 16.751 | 16.655 | omega_raw, gamma_raw | 2.352 | 2.17 M | 4.35 M | 0.19 M |

### dermamnist

| Modell | Parameter | gradientenaktiv | ohne Gradient | Zustand je Bild | Conv/Linear-MACs | profilierte FLOPs | elementweise Ausgaben |
|---|---:|---:|---|---:|---:|---:|---:|
| MultiStage DHO | 14.107 | 14.107 | — | 18.816 | 2.85 M | 5.70 M | 1.09 M |
| MultiStage Inertia | 14.107 | 14.095 | omega_raw | 18.816 | 2.85 M | 5.70 M | 0.87 M |
| MultiStage Leaky | 14.107 | 14.095 | omega_raw | 9.408 | 2.85 M | 5.70 M | 0.72 M |
| MultiStage Residual | 14.107 | 14.083 | omega_raw, gamma_raw | 9.408 | 2.85 M | 5.70 M | 0.64 M |
| TinyCNN-12 | 13.795 | 13.795 | — | — | 1.27 M | 2.54 M | 0.04 M |
| TinyCNN-14 | 18.613 | 18.613 | — | — | 1.68 M | 3.36 M | 0.05 M |
| ResNet-20 (w=4) | 17.483 | 17.483 | — | — | 2.02 M | 4.03 M | 0.09 M |
| ResNet-18 | 11.172.423 | 11.172.423 | — | — | 456.70 M | 913.40 M | 1.11 M |
| Patch-HORN dho | 12.295 | 12.295 | — | 1.024 | 7.27 M | 15.87 M | 0.35 M |
| Patch-HORN inertia | 12.295 | 12.263 | omega_raw | 1.024 | 7.27 M | 15.87 M | 0.28 M |
| Patch-HORN leaky | 12.295 | 12.263 | omega_raw | 512 | 7.27 M | 15.87 M | 0.23 M |
| Patch-HORN residual | 12.295 | 12.231 | omega_raw, gamma_raw | 512 | 7.27 M | 15.87 M | 0.20 M |
| Bottleneck dho | 16.771 | 16.771 | — | 4.704 | 2.34 M | 4.69 M | 0.30 M |
| Bottleneck inertia | 16.771 | 16.723 | omega_raw | 4.704 | 2.34 M | 4.69 M | 0.25 M |
| Bottleneck leaky | 16.771 | 16.723 | omega_raw | 2.352 | 2.34 M | 4.69 M | 0.21 M |
| Bottleneck residual | 16.771 | 16.675 | omega_raw, gamma_raw | 2.352 | 2.34 M | 4.69 M | 0.19 M |

### octmnist

| Modell | Parameter | gradientenaktiv | ohne Gradient | Zustand je Bild | Conv/Linear-MACs | profilierte FLOPs | elementweise Ausgaben |
|---|---:|---:|---|---:|---:|---:|---:|
| MultiStage DHO | 13.744 | 13.744 | — | 18.816 | 2.68 M | 5.36 M | 1.09 M |
| MultiStage Inertia | 13.744 | 13.732 | omega_raw | 18.816 | 2.68 M | 5.36 M | 0.87 M |
| MultiStage Leaky | 13.744 | 13.732 | omega_raw | 9.408 | 2.68 M | 5.36 M | 0.72 M |
| MultiStage Residual | 13.744 | 13.720 | omega_raw, gamma_raw | 9.408 | 2.68 M | 5.36 M | 0.64 M |
| TinyCNN-12 | 13.432 | 13.432 | — | — | 1.10 M | 2.20 M | 0.04 M |
| TinyCNN-14 | 18.190 | 18.190 | — | — | 1.48 M | 2.96 M | 0.05 M |
| ResNet-20 (w=4) | 17.360 | 17.360 | — | — | 1.96 M | 3.92 M | 0.09 M |
| ResNet-18 | 11.169.732 | 11.169.732 | — | — | 455.80 M | 911.60 M | 1.11 M |
| Patch-HORN dho | 10.852 | 10.852 | — | 1.024 | 7.25 M | 14.94 M | 0.35 M |
| Patch-HORN inertia | 10.852 | 10.820 | omega_raw | 1.024 | 7.25 M | 14.94 M | 0.28 M |
| Patch-HORN leaky | 10.852 | 10.820 | omega_raw | 512 | 7.25 M | 14.94 M | 0.23 M |
| Patch-HORN residual | 10.852 | 10.788 | omega_raw, gamma_raw | 512 | 7.25 M | 14.94 M | 0.20 M |
| Bottleneck dho | 16.408 | 16.408 | — | 4.704 | 2.17 M | 4.35 M | 0.30 M |
| Bottleneck inertia | 16.408 | 16.360 | omega_raw | 4.704 | 2.17 M | 4.35 M | 0.25 M |
| Bottleneck leaky | 16.408 | 16.360 | omega_raw | 2.352 | 2.17 M | 4.35 M | 0.21 M |
| Bottleneck residual | 16.408 | 16.312 | omega_raw, gamma_raw | 2.352 | 2.17 M | 4.35 M | 0.19 M |

### retinamnist

| Modell | Parameter | gradientenaktiv | ohne Gradient | Zustand je Bild | Conv/Linear-MACs | profilierte FLOPs | elementweise Ausgaben |
|---|---:|---:|---|---:|---:|---:|---:|
| MultiStage DHO | 14.009 | 14.009 | — | 18.816 | 2.85 M | 5.70 M | 1.09 M |
| MultiStage Inertia | 14.009 | 13.997 | omega_raw | 18.816 | 2.85 M | 5.70 M | 0.87 M |
| MultiStage Leaky | 14.009 | 13.997 | omega_raw | 9.408 | 2.85 M | 5.70 M | 0.72 M |
| MultiStage Residual | 14.009 | 13.985 | omega_raw, gamma_raw | 9.408 | 2.85 M | 5.70 M | 0.64 M |
| TinyCNN-12 | 13.697 | 13.697 | — | — | 1.27 M | 2.54 M | 0.04 M |
| TinyCNN-14 | 18.499 | 18.499 | — | — | 1.68 M | 3.36 M | 0.05 M |
| ResNet-20 (w=4) | 17.449 | 17.449 | — | — | 2.02 M | 4.03 M | 0.09 M |
| ResNet-18 | 11.171.397 | 11.171.397 | — | — | 456.70 M | 913.40 M | 1.11 M |
| Patch-HORN dho | 11.717 | 11.717 | — | 1.024 | 7.26 M | 15.85 M | 0.35 M |
| Patch-HORN inertia | 11.717 | 11.685 | omega_raw | 1.024 | 7.26 M | 15.85 M | 0.28 M |
| Patch-HORN leaky | 11.717 | 11.685 | omega_raw | 512 | 7.26 M | 15.85 M | 0.23 M |
| Patch-HORN residual | 11.717 | 11.653 | omega_raw, gamma_raw | 512 | 7.26 M | 15.85 M | 0.20 M |
| Bottleneck dho | 16.673 | 16.673 | — | 4.704 | 2.34 M | 4.69 M | 0.30 M |
| Bottleneck inertia | 16.673 | 16.625 | omega_raw | 4.704 | 2.34 M | 4.69 M | 0.25 M |
| Bottleneck leaky | 16.673 | 16.625 | omega_raw | 2.352 | 2.34 M | 4.69 M | 0.21 M |
| Bottleneck residual | 16.673 | 16.577 | omega_raw, gamma_raw | 2.352 | 2.34 M | 4.69 M | 0.19 M |

### tissuemnist

| Modell | Parameter | gradientenaktiv | ohne Gradient | Zustand je Bild | Conv/Linear-MACs | profilierte FLOPs | elementweise Ausgaben |
|---|---:|---:|---|---:|---:|---:|---:|
| MultiStage DHO | 13.940 | 13.940 | — | 18.816 | 2.68 M | 5.36 M | 1.09 M |
| MultiStage Inertia | 13.940 | 13.928 | omega_raw | 18.816 | 2.68 M | 5.36 M | 0.87 M |
| MultiStage Leaky | 13.940 | 13.928 | omega_raw | 9.408 | 2.68 M | 5.36 M | 0.72 M |
| MultiStage Residual | 13.940 | 13.916 | omega_raw, gamma_raw | 9.408 | 2.68 M | 5.36 M | 0.64 M |
| TinyCNN-12 | 13.628 | 13.628 | — | — | 1.10 M | 2.20 M | 0.04 M |
| TinyCNN-14 | 18.418 | 18.418 | — | — | 1.48 M | 2.96 M | 0.05 M |
| ResNet-20 (w=4) | 17.428 | 17.428 | — | — | 1.96 M | 3.92 M | 0.09 M |
| ResNet-18 | 11.171.784 | 11.171.784 | — | — | 455.80 M | 911.60 M | 1.11 M |
| Patch-HORN dho | 12.008 | 12.008 | — | 1.024 | 7.27 M | 14.98 M | 0.35 M |
| Patch-HORN inertia | 12.008 | 11.976 | omega_raw | 1.024 | 7.27 M | 14.98 M | 0.28 M |
| Patch-HORN leaky | 12.008 | 11.976 | omega_raw | 512 | 7.27 M | 14.98 M | 0.23 M |
| Patch-HORN residual | 12.008 | 11.944 | omega_raw, gamma_raw | 512 | 7.27 M | 14.98 M | 0.20 M |
| Bottleneck dho | 16.604 | 16.604 | — | 4.704 | 2.17 M | 4.35 M | 0.30 M |
| Bottleneck inertia | 16.604 | 16.556 | omega_raw | 4.704 | 2.17 M | 4.35 M | 0.25 M |
| Bottleneck leaky | 16.604 | 16.556 | omega_raw | 2.352 | 2.17 M | 4.35 M | 0.21 M |
| Bottleneck residual | 16.604 | 16.508 | omega_raw, gamma_raw | 2.352 | 2.17 M | 4.35 M | 0.19 M |

### organsmnist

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
| Patch-HORN dho | 12.875 | 12.875 | — | 1.024 | 7.28 M | 15.00 M | 0.35 M |
| Patch-HORN inertia | 12.875 | 12.843 | omega_raw | 1.024 | 7.28 M | 15.00 M | 0.28 M |
| Patch-HORN leaky | 12.875 | 12.843 | omega_raw | 512 | 7.28 M | 15.00 M | 0.23 M |
| Patch-HORN residual | 12.875 | 12.811 | omega_raw, gamma_raw | 512 | 7.28 M | 15.00 M | 0.20 M |
| Bottleneck dho | 16.751 | 16.751 | — | 4.704 | 2.17 M | 4.35 M | 0.30 M |
| Bottleneck inertia | 16.751 | 16.703 | omega_raw | 4.704 | 2.17 M | 4.35 M | 0.25 M |
| Bottleneck leaky | 16.751 | 16.703 | omega_raw | 2.352 | 2.17 M | 4.35 M | 0.21 M |
| Bottleneck residual | 16.751 | 16.655 | omega_raw, gamma_raw | 2.352 | 2.17 M | 4.35 M | 0.19 M |

## Zustandsupdates der mechanistischen Leiter

Alle vier Varianten sind **dieselbe** MultiStage-Architektur (Conv-Stem, 8 Oszillatorschritte auf der ersten Stufe, separable Kopplung K, GroupNorm+SiLU), nur die Zelle wechselt. Allokierte Parameter und Conv/Linear-MACs sind identisch; **nicht** identisch sind der Zustandsspeicher (2 gegen 1 Variable je Knoten und Ort) und die elementweisen Operationen je Schritt. Deshalb heißt es im Paper „identische Conv/Linear-MACs“, nicht „gleicher Rechenaufwand“.

| Zelle | Zustandsupdate je Schritt | Zustandsvariablen | ungenutzte Intrinsics |
|---|---|---:|---|
| `dho` | `y <- e^(-2γh)·y + h·(α·tanh(u + g·K(y)) − ω²·x);  x <- x + h·y` | 2 | keine |
| `inertia` | `y <- e^(-2γh)·y + h·α·tanh(u + g·K(y));  x <- x + h·y` | 2 | omega_raw |
| `leaky` | `x <- (1 − 2γh)·x + h·α·tanh(u + g·K(x))` | 1 | omega_raw |
| `residual` | `x <- x + h·α·tanh(u + g·K(x))` | 1 | omega_raw, gamma_raw |

u: Stem-Merkmale (in jedem Schritt eingespeist), g = C^(-1/2), h = 1. Ungenutzte Intrinsics bekommen keinen Gradienten; sie sind im Parameterbudget enthalten (12 bzw. 24 von rund 14.200 Parametern, < 0,2 %).
