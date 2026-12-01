# Zahlenblatt für das Manuskript

> Erzeugt von `paper/bvm2027/tools/paper_numbers.py` aus den eingefrorenen Ergebnisdateien. **Nicht von Hand ändern.** Test-Macro-AUROC in Prozent bzw. Prozentpunkten (P), sofern nicht anders angegeben; Intervalle 95 %, gepaart über 5 Seeds; * = Intervall schließt 0 aus.

Einzelläufe gelesen: 640 (erwartet 640).

## Tab. 1 — Test-Macro-AUROC (%), Mittel ± SD über 5 Seeds

| Datensatz | ms_dho | tinycnn12 | tinycnn14 | resnet20w4 | resnet18 | bn_dho | pt_dho | MS-DHO − TinyCNN-12 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Blood | 99.67 ± 0.03 | 99.65 ± 0.04 | 99.65 ± 0.03 | 99.48 ± 0.07 | 99.75 ± 0.03 | 99.69 ± 0.06 | 99.08 ± 0.04 | +0.02 [-0.05, +0.08] |
| Path | 96.86 ± 1.85 | 96.94 ± 1.23 | 96.21 ± 0.93 | 96.97 ± 0.63 | 98.38 ± 0.44 | 97.24 ± 0.96 | 95.90 ± 0.82 | -0.08 [-2.03, +1.87] |
| OrganA | 99.53 ± 0.03 | 99.57 ± 0.03 | 99.53 ± 0.05 | 99.37 ± 0.07 | 99.71 ± 0.04 | 99.53 ± 0.04 | 98.48 ± 0.32 | -0.04 [-0.08, -0.01]* |
| Derma | 92.44 ± 0.27 | 92.38 ± 0.26 | 92.46 ± 0.22 | 87.53 ± 0.91 | 91.21 ± 0.62 | 92.38 ± 0.28 | 90.24 ± 0.30 | +0.07 [-0.44, +0.57] |
| OCT | 95.58 ± 0.27 | 95.42 ± 0.47 | 95.44 ± 0.38 | 94.46 ± 0.38 | 94.56 ± 0.41 | 94.67 ± 0.14 | 92.32 ± 0.39 | +0.16 [-0.38, +0.69] |
| Retina | 73.52 ± 0.29 | 72.47 ± 2.73 | 73.21 ± 1.12 | 70.77 ± 1.41 | 71.98 ± 2.08 | 72.96 ± 1.10 | 70.95 ± 1.00 | +1.04 [-2.38, +4.47] |
| Tissue | 91.78 ± 0.08 | 91.24 ± 0.08 | 91.47 ± 0.09 | 91.47 ± 0.07 | 92.86 ± 0.17 | 91.58 ± 0.11 | 86.60 ± 0.16 | +0.54 [+0.39, +0.69]* |
| OrganS | 97.37 ± 0.13 | 97.40 ± 0.14 | 97.36 ± 0.09 | 96.78 ± 0.18 | 97.11 ± 0.23 | 97.26 ± 0.15 | 94.38 ± 0.21 | -0.04 [-0.24, +0.17] |

Parameter (allokiert) je Datensatz:

| Datensatz | ms_dho | tinycnn12 | tinycnn14 | resnet20w4 | resnet18 | bn_dho | pt_dho |
|---|---:|---:|---:|---:|---:|---:|---:|
| Blood | 14156 | 13844 | 18670 | 17500 | 11172936 | 16820 | 12584 |
| Path | 14205 | 13893 | 18727 | 17517 | 11173449 | 16869 | 12873 |
| OrganA | 14087 | 13775 | 18589 | 17479 | 11173323 | 16751 | 12875 |
| Derma | 14107 | 13795 | 18613 | 17483 | 11172423 | 16771 | 12295 |
| OCT | 13744 | 13432 | 18190 | 17360 | 11169732 | 16408 | 10852 |
| Retina | 14009 | 13697 | 18499 | 17449 | 11171397 | 16673 | 11717 |
| Tissue | 13940 | 13628 | 18418 | 17428 | 11171784 | 16604 | 12008 |
| OrganS | 14087 | 13775 | 18589 | 17479 | 11173323 | 16751 | 12875 |

* MS-DHO − TinyCNN-12: -0.08 … +1.04 P; Intervall > 0: ['Tissue'], < 0: ['OrganA']
* MS-DHO − tinycnn14: -0.01 … +0.65 P; > 0: ['Tissue'], < 0: []
* MS-DHO − resnet20w4: -0.11 … +4.91 P; > 0: ['Blood', 'OrganA', 'Derma', 'OCT', 'Retina', 'Tissue', 'OrganS'], < 0: []
* MS-DHO − PT-DHO (absolut): 0.58 … 5.19 P
* ResNet-18 unter MS-DHO auf: ['Derma', 'OCT', 'Retina', 'OrganS']

## Leiter je Architektur (Macro-AUROC, gepaart) und Welch Patch − MultiStage

### `dho − inertia`

| Datensatz | Patch-HORN | Bottleneck | MultiStage | PT − MS (Welch) |
|---|---|---|---|---|
| Blood | +1.46 [+1.10, +1.81]* | +0.03 [-0.05, +0.10] | -0.05 [-0.08, -0.02]* | +1.50 [+1.15, +1.86]* |
| Path | +0.42 [-0.57, +1.41] | -0.25 [-1.75, +1.25] | -0.01 [-2.24, +2.22] | +0.43 [-1.76, +2.63] |
| OrganA | +1.28 [+0.73, +1.82]* | +0.01 [-0.06, +0.09] | -0.06 [-0.13, +0.00] | +1.34 [+0.80, +1.88]* |
| Derma | +2.74 [+2.51, +2.97]* | -0.02 [-0.40, +0.37] | +0.10 [-0.05, +0.26] | +2.64 [+2.40, +2.87]* |
| OCT | +1.03 [+0.70, +1.36]* | -0.05 [-0.36, +0.25] | +0.37 [-0.37, +1.10] | +0.67 [-0.06, +1.39] |
| Retina | -2.27 [-3.81, -0.74]* | -0.74 [-2.52, +1.04] | -0.67 [-1.27, -0.08]* | -1.60 [-3.11, -0.09]* |
| Tissue | +0.62 [+0.26, +0.99]* | -0.14 [-0.26, -0.02]* | +0.01 [-0.13, +0.14] | +0.61 [+0.26, +0.97]* |
| OrganS | +0.67 [+0.32, +1.02]* | -0.03 [-0.35, +0.28] | -0.11 [-0.35, +0.13] | +0.78 [+0.42, +1.14]* |
* Patch-HORN: Mittel -2.27 … +2.74; > 0 auf 6/8 ['Blood', 'OrganA', 'Derma', 'OCT', 'Tissue', 'OrganS']; < 0 auf 1/8 ['Retina']; über Datensätze +0.74 [-0.44, +1.93]
* Bottleneck: Mittel -0.74 … +0.03; > 0 auf 0/8 []; < 0 auf 1/8 ['Tissue']; über Datensätze -0.15 [-0.36, +0.06]
* MultiStage: Mittel -0.67 … +0.37; > 0 auf 0/8 []; < 0 auf 2/8 ['Blood', 'Retina']; über Datensätze -0.05 [-0.30, +0.19]
* Welch PT − MS: > 0 auf 5/8 ['Blood', 'OrganA', 'Derma', 'Tissue', 'OrganS'], < 0 auf ['Retina']

### `inertia − leaky`

| Datensatz | Patch-HORN | Bottleneck | MultiStage | PT − MS (Welch) |
|---|---|---|---|---|
| Blood | -1.01 [-1.44, -0.58]* | -0.01 [-0.04, +0.03] | +0.01 [-0.02, +0.03] | -1.02 [-1.45, -0.59]* |
| Path | +0.78 [-0.95, +2.52] | -0.12 [-1.36, +1.12] | -0.37 [-1.59, +0.85] | +1.15 [-0.64, +2.95] |
| OrganA | -1.03 [-1.26, -0.81]* | +0.05 [-0.12, +0.21] | +0.04 [-0.04, +0.12] | -1.07 [-1.30, -0.85]* |
| Derma | -0.73 [-1.31, -0.15]* | +0.50 [+0.20, +0.80]* | -0.10 [-0.47, +0.27] | -0.63 [-1.21, -0.04]* |
| OCT | -0.75 [-1.43, -0.06]* | +0.15 [-0.29, +0.58] | -0.15 [-0.68, +0.39] | -0.60 [-1.33, +0.13] |
| Retina | +1.16 [-0.07, +2.39] | +2.22 [+1.01, +3.43]* | +0.99 [+0.54, +1.43]* | +0.17 [-1.03, +1.38] |
| Tissue | +0.50 [+0.12, +0.88]* | +0.16 [-0.00, +0.32] | -0.05 [-0.20, +0.10] | +0.55 [+0.17, +0.93]* |
| OrganS | -1.28 [-1.50, -1.07]* | +0.01 [-0.20, +0.21] | -0.04 [-0.33, +0.25] | -1.24 [-1.55, -0.94]* |
* Patch-HORN: Mittel -1.28 … +1.16; > 0 auf 1/8 ['Tissue']; < 0 auf 5/8 ['Blood', 'OrganA', 'Derma', 'OCT', 'OrganS']; über Datensätze -0.29 [-1.09, +0.50]
* Bottleneck: Mittel -0.12 … +2.22; > 0 auf 2/8 ['Derma', 'Retina']; < 0 auf 0/8 []; über Datensätze +0.37 [-0.27, +1.01]
* MultiStage: Mittel -0.37 … +0.99; > 0 auf 1/8 ['Retina']; < 0 auf 0/8 []; über Datensätze +0.04 [-0.30, +0.38]
* Welch PT − MS: > 0 auf 1/8 ['Tissue'], < 0 auf ['Blood', 'OrganA', 'Derma', 'OrganS']

### `leaky − residual`

| Datensatz | Patch-HORN | Bottleneck | MultiStage | PT − MS (Welch) |
|---|---|---|---|---|
| Blood | +0.27 [-0.02, +0.55] | +0.01 [-0.02, +0.05] | +0.00 [-0.02, +0.03] | +0.26 [-0.02, +0.55] |
| Path | -0.08 [-1.82, +1.66] | -0.04 [-0.83, +0.75] | +0.30 [-1.10, +1.69] | -0.37 [-2.24, +1.50] |
| OrganA | +0.24 [+0.05, +0.43]* | +0.01 [-0.09, +0.12] | -0.05 [-0.15, +0.06] | +0.29 [+0.10, +0.48]* |
| Derma | +2.31 [+0.61, +4.00]* | +0.03 [-0.49, +0.55] | -0.15 [-0.37, +0.06] | +2.46 [+0.77, +4.15]* |
| OCT | +4.51 [-0.26, +9.29] | -0.29 [-0.64, +0.07] | +0.13 [-0.58, +0.83] | +4.39 [-0.36, +9.13] |
| Retina | +3.38 [-1.75, +8.50] | -1.38 [-3.65, +0.88] | -0.68 [-1.46, +0.11] | +4.05 [-1.04, +9.15] |
| Tissue | +2.05 [+0.93, +3.16]* | +0.03 [-0.09, +0.14] | -0.05 [-0.14, +0.04] | +2.10 [+0.99, +3.21]* |
| OrganS | +0.37 [+0.24, +0.50]* | +0.02 [-0.09, +0.13] | +0.08 [-0.23, +0.39] | +0.29 [-0.01, +0.60] |
* Patch-HORN: Mittel -0.08 … +4.51; > 0 auf 4/8 ['OrganA', 'Derma', 'Tissue', 'OrganS']; < 0 auf 0/8 []; über Datensätze +1.63 [+0.21, +3.05]*
* Bottleneck: Mittel -1.38 … +0.03; > 0 auf 0/8 []; < 0 auf 0/8 []; über Datensätze -0.20 [-0.61, +0.21]
* MultiStage: Mittel -0.68 … +0.30; > 0 auf 0/8 []; < 0 auf 0/8 []; über Datensätze -0.05 [-0.29, +0.19]
* Welch PT − MS: > 0 auf 3/8 ['OrganA', 'Derma', 'Tissue'], < 0 auf []

### `dho − leaky`

| Datensatz | Patch-HORN | Bottleneck | MultiStage | PT − MS (Welch) |
|---|---|---|---|---|
| Blood | +0.45 [+0.30, +0.59]* | +0.02 [-0.04, +0.08] | -0.04 [-0.09, +0.01] | +0.49 [+0.35, +0.62]* |
| Path | +1.20 [-0.95, +3.36] | -0.37 [-2.17, +1.43] | -0.38 [-3.54, +2.78] | +1.59 [-1.66, +4.84] |
| OrganA | +0.24 [-0.23, +0.72] | +0.06 [-0.05, +0.17] | -0.02 [-0.15, +0.10] | +0.27 [-0.20, +0.74] |
| Derma | +2.01 [+1.44, +2.59]* | +0.49 [-0.06, +1.03] | +0.00 [-0.31, +0.31] | +2.01 [+1.44, +2.59]* |
| OCT | +0.29 [-0.72, +1.30] | +0.09 [-0.19, +0.38] | +0.22 [-0.16, +0.60] | +0.07 [-0.93, +1.06] |
| Retina | -1.11 [-2.49, +0.26] | +1.48 [-1.20, +4.16] | +0.31 [-0.31, +0.94] | -1.43 [-2.78, -0.07]* |
| Tissue | +1.12 [+0.77, +1.48]* | +0.02 [-0.20, +0.25] | -0.04 [-0.12, +0.04] | +1.16 [+0.82, +1.51]* |
| OrganS | -0.61 [-0.84, -0.38]* | -0.03 [-0.28, +0.22] | -0.15 [-0.35, +0.05] | -0.46 [-0.72, -0.21]* |
* Patch-HORN: Mittel -1.11 … +2.01; > 0 auf 3/8 ['Blood', 'Derma', 'Tissue']; < 0 auf 1/8 ['OrganS']; über Datensätze +0.45 [-0.39, +1.29]
* Bottleneck: Mittel -0.37 … +1.48; > 0 auf 0/8 []; < 0 auf 0/8 []; über Datensätze +0.22 [-0.25, +0.69]
* MultiStage: Mittel -0.38 … +0.31; > 0 auf 0/8 []; < 0 auf 0/8 []; über Datensätze -0.01 [-0.19, +0.17]
* Welch PT − MS: > 0 auf 3/8 ['Blood', 'Derma', 'Tissue'], < 0 auf ['Retina', 'OrganS']

* Patch-HORN `dho − inertia` Accuracy über Datensätze: +2.78 [+0.42, +5.15]*

## Kosten

* Benchmark-Job 1825808, GPU: NVIDIA GeForce RTX 3080, torch 2.6.0, CUDA (torch) 12.6
* Inferenz fp32 ms_dho: bloodmnist/bs1: 2.439 ms, bloodmnist/bs64: 2.523 ms, organamnist/bs1: 2.490 ms, organamnist/bs64: 2.552 ms, pathmnist/bs1: 2.497 ms, pathmnist/bs64: 2.599 ms
* Inferenz fp32 bn_dho: bloodmnist/bs1: 2.457 ms, bloodmnist/bs64: 2.519 ms, organamnist/bs1: 2.470 ms, organamnist/bs64: 2.480 ms, pathmnist/bs1: 2.428 ms, pathmnist/bs64: 2.503 ms
* Inferenz fp32 pt_dho: bloodmnist/bs1: 11.501 ms, bloodmnist/bs64: 11.428 ms, organamnist/bs1: 11.236 ms, organamnist/bs64: 11.385 ms, pathmnist/bs1: 11.642 ms, pathmnist/bs64: 11.617 ms
* Inferenz fp32 tinycnn12: bloodmnist/bs1: 0.409 ms, bloodmnist/bs64: 0.429 ms, organamnist/bs1: 0.442 ms, organamnist/bs64: 0.436 ms, pathmnist/bs1: 0.407 ms, pathmnist/bs64: 0.428 ms
* Inferenz fp32 tinycnn14: bloodmnist/bs1: 0.410 ms, bloodmnist/bs64: 0.424 ms, organamnist/bs1: 0.467 ms, organamnist/bs64: 0.429 ms, pathmnist/bs1: 0.407 ms, pathmnist/bs64: 0.424 ms
* Inferenz fp32 resnet20w4: bloodmnist/bs1: 1.674 ms, bloodmnist/bs64: 1.574 ms, organamnist/bs1: 1.716 ms, organamnist/bs64: 1.601 ms, pathmnist/bs1: 1.659 ms, pathmnist/bs64: 1.572 ms
* Inferenz fp32 resnet18: bloodmnist/bs1: 1.892 ms, bloodmnist/bs64: 4.213 ms, organamnist/bs1: 1.901 ms, organamnist/bs64: 4.203 ms, pathmnist/bs1: 1.842 ms, pathmnist/bs64: 4.199 ms
* Latenzverhältnis ms_dho / tinycnn12 @ ('bloodmnist', 1): 6.0×
* Latenzverhältnis ms_dho / tinycnn12 @ ('bloodmnist', 64): 5.9×
* Latenzverhältnis ms_dho / tinycnn12 @ ('pathmnist', 1): 6.1×
* Latenzverhältnis ms_dho / tinycnn12 @ ('pathmnist', 64): 6.1×
* Latenzverhältnis ms_dho / tinycnn12 @ ('organamnist', 1): 5.6×
* Latenzverhältnis ms_dho / tinycnn12 @ ('organamnist', 64): 5.9×
* Latenzverhältnis bn_dho / tinycnn12 @ ('bloodmnist', 1): 6.0×
* Latenzverhältnis bn_dho / tinycnn12 @ ('bloodmnist', 64): 5.9×
* Latenzverhältnis bn_dho / tinycnn12 @ ('pathmnist', 1): 6.0×
* Latenzverhältnis bn_dho / tinycnn12 @ ('pathmnist', 64): 5.8×
* Latenzverhältnis bn_dho / tinycnn12 @ ('organamnist', 1): 5.6×
* Latenzverhältnis bn_dho / tinycnn12 @ ('organamnist', 64): 5.7×
* Latenzverhältnis pt_dho / tinycnn12 @ ('bloodmnist', 1): 28.1×
* Latenzverhältnis pt_dho / tinycnn12 @ ('bloodmnist', 64): 26.6×
* Latenzverhältnis pt_dho / tinycnn12 @ ('pathmnist', 1): 28.6×
* Latenzverhältnis pt_dho / tinycnn12 @ ('pathmnist', 64): 27.1×
* Latenzverhältnis pt_dho / tinycnn12 @ ('organamnist', 1): 25.4×
* Latenzverhältnis pt_dho / tinycnn12 @ ('organamnist', 64): 26.1×
* Trainingszeit je Lauf MS-DHO / TinyCNN-12: Blood 6.2×, Path 6.3×, OrganA 7.1×, Derma 6.6×, OCT 6.3×, Retina 5.5×, Tissue 6.0×, OrganS 6.7×
* Trainingszeit je Lauf PT-DHO / TinyCNN-12: Blood 10.8×, Path 10.8×, OrganA 12.3×, Derma 10.9×, OCT 10.7×, Retina 11.7×, Tissue 10.0×, OrganS 11.8×
* Conv/Linear-MACs ms_dho: 2.68 M, 2.68 M, 2.68 M, 2.85 M, 2.85 M, 2.85 M, 2.85 M
* Conv/Linear-MACs bn_dho: 2.17 M, 2.17 M, 2.17 M, 2.34 M, 2.34 M, 2.34 M, 2.34 M
* Conv/Linear-MACs pt_dho: 7.25 M, 7.26 M, 7.27 M, 7.27 M, 7.28 M, 7.28 M
* Conv/Linear-MACs tinycnn12: 1.10 M, 1.10 M, 1.10 M, 1.27 M, 1.27 M, 1.27 M, 1.27 M
* MACs-Verhältnis ms_dho / tinycnn12: 2.24 … 2.44×
* MACs-Verhältnis bn_dho / tinycnn12: 1.84 … 1.97×
* MACs-Verhältnis pt_dho / tinycnn12: 5.72 … 6.61×
* ungenutzte Parameter ms_inertia: [12] (max. 0.09 %)
* ungenutzte Parameter ms_residual: [24] (max. 0.17 %)
* ungenutzte Parameter bn_inertia: [48] (max. 0.29 %)
* ungenutzte Parameter bn_residual: [96] (max. 0.59 %)
* ungenutzte Parameter pt_inertia: [32] (max. 0.29 %)
* ungenutzte Parameter pt_residual: [64] (max. 0.59 %)

## Zustand (Wachstum rms_T/rms_1, Participation Ratio pr_cov; Mittelwerte)

* Patch-HORN: Wachstum dho 10.3 … 38.1, inertia 52.6 … 660.3, leaky 1.9 … 21.2; inertia/dho 4.0 … 24.4×
  PR dho < PR inertia (Mittel) auf 8/8
* Bottleneck: Wachstum dho 29.0 … 39.9, inertia 34.7 … 40.3, leaky 7.6 … 8.9; inertia/dho 1.0 … 1.2×
  PR dho < PR inertia (Mittel) auf 4/8
* MultiStage: Wachstum dho 28.6 … 32.8, inertia 36.5 … 43.5, leaky 7.9 … 8.9; inertia/dho 1.3 … 1.3×
  PR dho < PR inertia (Mittel) auf 3/8

## Gelernte Frequenzen (post hoc, `dho`)

Definitionen: Zyklen je Unroll = ω·T/(2π) je Knoten. „Zyklen-Median“ = Median über Seeds des Knotenmedians. „Zyklen-Maximum“ = Maximum über **alle** Knoten und Seeds (so im Paper). `EXPERIMENTE_LOG.md` nennt als Maximum das **Mittel über Seeds** des Knotenmaximums (MS 0,39–0,44, BN ≤ 0,90, PT 3,6–6,6) — gleiche Daten, andere Aggregation.

| Architektur | T | ω-Median je Datensatz (min … max) | Zyklen-Median | Zyklen-Maximum |
|---|---:|---|---|---|
| ms_dho | 8 | 0.159 … 0.190 | 0.20 … 0.24 | 0.45 … 0.49 (Mittel über Seeds: 0.39 … 0.44) |
|  |  | je Datensatz: Blood 0.184, Path 0.159, OrganA 0.174, Derma 0.168, OCT 0.190, Retina 0.161, Tissue 0.180, OrganS 0.164 | Blood 0.23, Path 0.20, OrganA 0.22, Derma 0.21, OCT 0.24, Retina 0.20, Tissue 0.23, OrganS 0.21 | ζ Blood 0.06, Path 0.06, OrganA 0.05, Derma 0.06, OCT 0.06, Retina 0.06, Tissue 0.05, OrganS 0.06 |
| bn_dho | 8 | 0.011 … 0.286 | 0.01 … 0.36 | 0.07 … 1.05 (Mittel über Seeds: 0.05 … 0.90) |
|  |  | je Datensatz: Blood 0.048, Path 0.019, OrganA 0.036, Derma 0.110, OCT 0.019, Retina 0.286, Tissue 0.011, OrganS 0.046 | Blood 0.06, Path 0.02, OrganA 0.05, Derma 0.14, OCT 0.02, Retina 0.36, Tissue 0.01, OrganS 0.06 | ζ Blood 0.05, Path 0.04, OrganA 0.04, Derma 0.07, OCT 0.04, Retina 0.07, Tissue 0.04, OrganS 0.05 |
| pt_dho | 49 | 0.171 … 0.275 | 1.33 … 2.15 | 4.74 … 10.62 (Mittel über Seeds: 3.59 … 6.57) |
|  |  | je Datensatz: Blood 0.171, Path 0.186, OrganA 0.172, Derma 0.204, OCT 0.275, Retina 0.189, Tissue 0.240, OrganS 0.190 | Blood 1.33, Path 1.46, OrganA 1.34, Derma 1.59, OCT 2.15, Retina 1.47, Tissue 1.87, OrganS 1.48 | ζ Blood 0.06, Path 0.37, OrganA 0.09, Derma 0.06, OCT 0.62, Retina 0.05, Tissue 0.23, OrganS 0.07 |

## Positivkontrolle (Accuracy %, 95-%-KI)

* horn_dho: 97.01 [96.47, 97.55], 1480 Parameter, LR 0.01, Training 28 s
* horn_inertia: 71.95 [69.98, 73.92], 1480 Parameter, LR 0.03, Training 23 s
* horn_leaky: 84.61 [82.52, 86.69], 1480 Parameter, LR 0.03, Training 24 s
* conv1d_w5: 97.17 [96.72, 97.62], 1548 Parameter, LR 0.03, Training 2 s
* conv1d_w7: 97.56 [97.48, 97.65], 2864 Parameter, LR 0.03, Training 2 s
* conv1d_w10: 97.75 [97.30, 98.19], 5588 Parameter, LR 0.01, Training 2 s
* conv1d_w15: 97.95 [97.78, 98.12], 12128 Parameter, LR 0.01, Training 3 s
* conv1d_w22: 98.09 [97.87, 98.32], 25484 Parameter, LR 0.01, Training 3 s
* conv1d_w32: 98.19 [97.99, 98.39], 53064 Parameter, LR 0.03, Training 2 s

## Synthetische Frequenzaufgabe — gepaarte Differenzen über die Seeds 1–5

Einzelläufe gelesen: 45. Accuracy in Prozentpunkten; die Seeds bestimmen Initialisierung und Batch-Reihenfolge, die Daten sind für alle Modelle identisch (Seeds 0/2/1).

| Vergleich | n | Differenz [95-%-KI] |
|---|---:|---|
| `horn_dho` − `horn_inertia` | 5 | +25.06 [+23.08, +27.04]* |
| `horn_dho` − `horn_leaky` | 5 | +12.40 [+10.45, +14.36]* |
| `horn_dho` − `conv1d_w5` | 5 | -0.16 [-0.91, +0.59] |
| `horn_dho` − `conv1d_w32` | 5 | -1.18 [-1.88, -0.48]* |

## Folgeexperiment EEG/EKG (`seq-1`, vorab festgelegt)

Einzelläufe gelesen: 90 (erwartet 90). Primärmetrik Sleep-EDF-20 Macro-F1, PTB-XL Macro-AUROC, beides in %; Differenzen gepaart über die Seeds 1–5.

### Sleep-EDF-20 (`sleepedf20`), Test

| Modell | n | macro_f1 (Mittel ± SD) | Params | Linear-MACs | s/Epoche | LR |
|---|---:|---:|---:|---:|---:|---:|
| `dho_power` | 5 | 73.09 ± 0.62 | 17,797 | 25.0 M | 12.12 | 0.01 |
| `dho_last` | 5 | 68.52 ± 1.89 | 17,797 | 25.0 M | 11.07 | 0.03 |
| `leaky_power` | 5 | 60.32 ± 1.35 | 17,797 | 25.0 M | 10.17 | 0.01 |
| `leaky_last` | 5 | 67.60 ± 1.17 | 17,797 | 25.0 M | 8.76 | 0.1 |
| `inertia_power` | 5 | 58.93 ± 0.45 | 17,797 | 25.0 M | 10.01 | 0.1 |
| `inertia_last` | 5 | 58.74 ± 1.11 | 17,797 | 25.0 M | 8.94 | 0.01 |
| `residual_power` | 5 | 60.11 ± 0.84 | 17,797 | 25.0 M | 7.65 | 0.03 |
| `residual_last` | 5 | 60.26 ± 0.72 | 17,797 | 25.0 M | 6.55 | 0.03 |
| `cnn1d` | 5 | 74.51 ± 0.95 | 18,246 | 6.4 M | 0.85 | 0.001 |

* Trainingszeit je Epoche `dho_power` / `cnn1d`: 12.12 s / 0.85 s = 14×
* Trainingszeit je Epoche `dho_last` / `cnn1d`: 11.07 s / 0.85 s = 13×

| Vergleich | Rolle | Differenz [95-%-KI] | 90-%-KI | Einordnung |
|---|---|---|---|---|
| `dho_power` − `inertia_power` | H1 | +14.16 [+13.42, +14.91]* | [+13.59, +14.74] | Intervall > 0 |
| `dho_last` − `inertia_last` | H1b | +9.78 [+6.56, +13.00]* | [+7.31, +12.26] | Intervall > 0 |
| `dho_power` − `leaky_power` | descriptive | +12.77 [+10.56, +14.98]* | [+11.07, +14.47] | Intervall > 0 |
| `dho_last` − `leaky_last` | descriptive | +0.93 [-1.85, +3.70] | [-1.20, +3.06] | n.s. |
| `dho_power` − `cnn1d` | H2 | -1.42 [-2.97, +0.14] | [-2.61, -0.22] | nicht äquivalent (±2 P) |

* Nebenmetriken `dho_power` / `cnn1d` (% außer bce): accuracy 80.744 / 81.059, kappa 72.996 / 73.565, macro_auroc 95.406 / 95.967

* `dho_power` (alle Knoten und Seeds zusammengefasst): Median ζ 0.026; 69 % der Knoten ζ < 0.05; 62 % im Band 0.5–4 Hz
* `dho_last` (alle Knoten und Seeds zusammengefasst): Median ζ 0.077; 32 % der Knoten ζ < 0.05; 54 % im Band 0.5–4 Hz
* Daten: Train/Val/Test 28,132 / 5,038 / 9,137; 30 Epochen, Batch 256

### PTB-XL (`ptbxl_super`), Test

| Modell | n | macro_auroc (Mittel ± SD) | Params | Linear-MACs | s/Epoche | LR |
|---|---:|---:|---:|---:|---:|---:|
| `dho_power` | 5 | 90.63 ± 0.77 | 19,077 | 17.9 M | 4.91 | 0.1 |
| `dho_last` | 5 | 88.84 ± 0.28 | 19,077 | 17.9 M | 4.57 | 0.03 |
| `leaky_power` | 5 | 86.71 ± 0.31 | 19,077 | 17.9 M | 4.00 | 0.03 |
| `leaky_last` | 5 | 86.66 ± 0.10 | 19,077 | 17.9 M | 3.64 | 0.01 |
| `inertia_power` | 5 | 85.11 ± 0.26 | 19,077 | 17.9 M | 4.01 | 0.01 |
| `inertia_last` | 5 | 83.43 ± 0.31 | 19,077 | 17.9 M | 3.73 | 0.03 |
| `residual_power` | 5 | 84.73 ± 0.19 | 19,077 | 17.9 M | 3.06 | 0.01 |
| `residual_last` | 5 | 85.97 ± 0.13 | 19,077 | 17.9 M | 2.69 | 0.03 |
| `cnn1d` | 5 | 91.78 ± 0.09 | 19,185 | 4.2 M | 0.23 | 0.01 |

* Trainingszeit je Epoche `dho_power` / `cnn1d`: 4.91 s / 0.23 s = 22×
* Trainingszeit je Epoche `dho_last` / `cnn1d`: 4.57 s / 0.23 s = 20×

| Vergleich | Rolle | Differenz [95-%-KI] | 90-%-KI | Einordnung |
|---|---|---|---|---|
| `dho_power` − `inertia_power` | H1 | +5.52 [+4.79, +6.25]* | [+4.96, +6.08] | Intervall > 0 |
| `dho_last` − `inertia_last` | H1b | +5.41 [+4.95, +5.87]* | [+5.06, +5.76] | Intervall > 0 |
| `dho_power` − `leaky_power` | descriptive | +3.91 [+2.63, +5.20]* | [+2.93, +4.90] | Intervall > 0 |
| `dho_last` − `leaky_last` | descriptive | +2.18 [+1.74, +2.61]* | [+1.84, +2.51] | Intervall > 0 |
| `dho_power` − `cnn1d` | H2 | -1.15 [-2.13, -0.16]* | [-1.91, -0.39] | im Rand ±2 P |

* Nebenmetriken `dho_power` / `cnn1d` (% außer bce): bce 0.309 / 0.298

* `dho_power` (alle Knoten und Seeds zusammengefasst): Median ζ 0.083; 22 % der Knoten ζ < 0.05; 58 % im Band 0.5–4 Hz
* `dho_last` (alle Knoten und Seeds zusammengefasst): Median ζ 0.109; 14 % der Knoten ζ < 0.05; 45 % im Band 0.5–4 Hz
* Daten: Train/Val/Test 17,084 / 2,146 / 2,158; 30 Epochen, Batch 256

## Energie-Readout in Patch-HORN (`power-1`, **explorativ**, nachträglich beschlossen)

Einzelläufe gelesen: 80 (erwartet 80), gepaart mit den `ext-1`-Läufen `final_pt_dho` und `final_pt_inertia`. Test-Macro-AUROC in Prozentpunkten; je Datensatz gepaart über 5 Seeds, die Spalte „über Datensätze“ ist das t-Intervall über die acht Datensatzeffekte (n = 8).

| Vergleich | Blood | Path | OrganA | Derma | OCT | Retina | Tissue | OrganS | über Datensätze | > 0 | < 0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| DHO: Energie − Endzustand | -0.37* | +0.68 | -0.58* | -0.41 | -0.98* | +2.64* | -1.21* | -0.06 | -0.04 [-1.06, +0.99] | 1/8 ['Retina'] | 4/8 ['Blood', 'OrganA', 'OCT', 'Tissue'] |
| Inertia: Energie − Endzustand | -0.06 | -1.00* | -0.03 | -2.93* | -2.60* | -2.46 | -5.89* | -0.38 | -1.92 [-3.59, -0.25]* | 0/8 [] | 4/8 ['Path', 'Derma', 'OCT', 'Tissue'] |
| DHO − Inertia mit Energie-Readout | +1.14* | +2.10* | +0.72* | +5.26* | +2.66* | +2.82 | +5.30* | +0.99* | +2.63 [+1.11, +4.14]* | 7/8 ['Blood', 'Path', 'OrganA', 'Derma', 'OCT', 'Tissue', 'OrganS'] | 0/8 [] |
| (DHO − Inertia)_Energie − (DHO − Inertia)_Endzustand | -0.31 | +1.68* | -0.55 | +2.52* | +1.62 | +5.10* | +4.68* | +0.32 | +1.88 [+0.10, +3.67]* | 4/8 ['Path', 'Derma', 'Retina', 'Tissue'] | 0/8 [] |

Absolute Mittelwerte (Test-Macro-AUROC %, Mittel ± SD über 5 Seeds):

| Datensatz | dho Energie | dho Endzustand | inertia Energie | inertia Endzustand |
|---|---:|---:|---:|---:|
| Blood | 98.71 ± 0.11 | 99.08 ± 0.04 | 97.57 ± 0.17 | 97.63 ± 0.28 |
| Path | 96.58 ± 0.64 | 95.90 ± 0.82 | 94.47 ± 0.44 | 95.48 ± 0.19 |
| OrganA | 97.90 ± 0.14 | 98.48 ± 0.32 | 97.18 ± 0.18 | 97.21 ± 0.16 |
| Derma | 89.82 ± 0.15 | 90.24 ± 0.30 | 84.56 ± 0.64 | 87.50 ± 0.25 |
| OCT | 91.34 ± 0.24 | 92.32 ± 0.39 | 88.68 ± 1.44 | 91.29 ± 0.16 |
| Retina | 73.59 ± 1.32 | 70.95 ± 1.00 | 70.77 ± 1.91 | 73.23 ± 0.82 |
| Tissue | 85.38 ± 0.27 | 86.60 ± 0.16 | 80.08 ± 0.55 | 85.97 ± 0.23 |
| OrganS | 94.32 ± 0.16 | 94.38 ± 0.21 | 93.33 ± 0.22 | 93.71 ± 0.19 |

