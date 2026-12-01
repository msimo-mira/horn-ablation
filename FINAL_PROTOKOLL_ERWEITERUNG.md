# Protokoll der Erweiterung — BVM 2027 (Variante B)

> **Festgelegt am 29.09.2026, bevor ein Lauf der Erweiterung gestartet wurde.**
> Maschinenlesbar: [`analysis/final_protocol.py`](analysis/final_protocol.py), Abschnitt
> „Erweiterung“, Version `bvm2027-ext-1`, SHA-256 `ext_protocol_sha256()` (in jedem Lauf gespeichert).
> Das v1-Protokoll ([`FINAL_PROTOKOLL.md`](FINAL_PROTOKOLL.md), SHA-256 `6a3b5e94…`) und seine
> 120 Läufe bleiben unverändert; ihr Ergebnis ([`FINAL_ERGEBNISSE.md`](FINAL_ERGEBNISSE.md)) ist der
> Hauptbefund für MultiStage und wird durch nichts hier ersetzt.

## 1. Offenlegung

Diese Erweiterung wurde **nach** der Auswertung der v1-Matrix beschlossen (28.09.: die
Rückstellkraft bringt in MultiStage keinen Vorteil). Die Frage ist aus den explorativen
Befunden abgeleitet und war vorher nicht vorab festgelegt. Bekannt waren beim Festlegen:

| Befund (explorativ, altes Protokoll) | Zahl |
|---|---|
| Patch-HORN, CIFAR-10, 5 Seeds (E17): `dho − inertia` | +1,44 P [+0,86, +2,01] Accuracy |
| Bottleneck, CIFAR-10, 3 Seeds (`l4bn`): `dho − inertia` | +0,47 P [−2,20, +3,14], n.s. |
| MultiStage, final v1: `dho − inertia` | Blood −0,05, Path −0,01, OrganA −0,06 P AUROC |
| Patch-HORN `dho − leaky` auf den neuen Datensätzen (P1, 5 Seeds, Accuracy) | Derma +3,07*, Tissue +2,37*, OCT +1,54, Retina +0,45, OrganS **−1,22*** |
| E18 (Patch-HORN, CIFAR-10, 1 Seed, 12 Epochen) | Wachstum 105× (`inertia`) gegen 22× (`dho`), PR 5,4 gegen 12,7 |

`dho − inertia` wurde auf keinem MedMNIST-Datensatz je in Patch-HORN oder Bottleneck gemessen.

## 2. Frage und Hypothesen

**Frage:** Hängt der Beitrag der Rückstellkraft davon ab, welche Rolle die Oszillatordynamik
im Netz spielt?

| Architektur | Rolle der Zeit | Parameter im Oszillatorblock | MACs in der Rekurrenz |
|---|---|---:|---:|
| Patch-HORN (`pt_*`) | Sequenz: jeder Schritt ein neuer 4×4-Patch, 49 Schritte | 9.376 von 12.873 (73 %) | 99 % |
| Bottleneck (`bn_*`) | Verfeinerung: 8 Schritte, konstanter Eingang, 7×7, 48 Kanäle | 2.976 von 16.869 (18 %) | 46 % |
| MultiStage (`ms_*`, v1) | Verfeinerung: 8 Schritte, konstanter Eingang, 28×28, 12 Kanäle | 312 von 14.205 (2 %) | 55 % |

(Werte für PathMNIST.)

* **H1 (primär):** In Patch-HORN ist `dho − inertia` (Test-Macro-AUROC) > 0.
* **H2 (Architekturabhängigkeit):** Der Effekt ist in Patch-HORN größer als in MultiStage;
  Bottleneck liegt dazwischen oder bei MultiStage (dieselbe Rolle der Zeit, mehr Oszillator-
  Parameter).
* **H3 (Mechanismus, Replikation von E18):** In Patch-HORN wächst der Zustand ohne
  Rückstellkraft stärker (`growth(inertia) > growth(dho)`) und die Participation Ratio ist mit
  Rückstellkraft höher (`pr_cov(dho) > pr_cov(inertia)`); in Bottleneck und MultiStage sind
  beide Unterschiede kleiner.

Deskriptiv: die übrigen Leiterschritte (`inertia − leaky`, `leaky − residual`, `dho − leaky`)
je Architektur; die sechs v1-Vergleiche (Leiter, TinyCNN-12/14, ResNet-20) auf den fünf neuen
Datensätzen; ResNet-18 als Kontext.

## 3. Datensätze

Die drei v1-Datensätze und **fünf neue**, nach einem einzigen Kriterium: ResNet-18 unter
eigenem Protokoll mit Test-Accuracy < 0,80 (E25, P1) — also die Datensätze, auf denen der
Benchmark nicht an der Decke liegt.

| Datensatz | ResNet-18 (Acc) | Klassen | Train / Val / Test | Hinweis |
|---|---:|---:|---|---|
| DermaMNIST | 0,729 | 7 | 7.007 / 1.003 / 2.005 | |
| OCTMNIST | 0,741 | 4 | 97.477 / 10.832 / 1.000 | |
| RetinaMNIST | 0,537 | 5 | 1.080 / 120 / 400 | in MedMNIST ordinal; hier wie bisher 5-Klassen-Klassifikation; Validierung nur 120 Bilder |
| TissueMNIST | 0,682 | 8 | 165.466 / 23.640 / 47.280 | |
| OrganSMNIST | 0,780 | 11 | 13.932 / 2.452 / 8.827 | keine Spiegelung (wie v1: ohnehin keine Augmentierung) |

Alle Dateien liegen auf dem Cluster, MD5 gegen `medmnist.INFO` geprüft (29.09.).

## 4. Was gleich bleibt

Training (`TRAIN`), Checkpoint-Regel (Validierungs-Macro-AUROC), Metriken, Seeds 1–5,
LR-Gitter und Auswahlregel, Development-Datensatz PathMNIST mit Seed 0 — **identisch zu v1**.
Die acht v1-Modelle behalten ihre eingefrorenen LRs (`results/final/frozen/*.json`) auch auf
den neuen Datensätzen; es wird für sie nichts neu gesucht.

## 5. Was neu ist

* **Patch-HORN**, unverändert aus E17/P1: `num_nodes=32, patch_size=4, num_conv_hidden_layers=1,
  group_norm_groups=8, intrinsics="hetero_trainable", param_mode="bounded", damping="implicit",
  readout="last"`, Zellen `dho`/`inertia`/`leaky`/`residual`.
* **Bottleneck**, unverändert aus der CIFAR-Leiter `l4bn`: `width=12, stages=3, steps=8,
  coupling="separable"`, dieselben vier Zellen.
* Für diese acht Modelle eine LR-Suche nach v1-Regel (PathMNIST-Validierung, Seed 0,
  {0,003; 0,01; 0,03; 0,1; 0,3}), danach eingefroren.
* Keine weitere Architektursuche; keine anderen Konfigurationen.

## 6. Matrix

| Block | Modelle × Datensätze × Seeds | Läufe |
|---|---|---:|
| LR-Suche | 8 neue Modelle × 5 LRs | 40 |
| Patch-HORN-Leiter | 4 × 8 × 5 | 160 |
| Bottleneck-Leiter | 4 × 8 × 5 | 160 |
| v1-Modelle auf den neuen Datensätzen (Priorität A) | 7 × 5 × 5 | 175 |
| ResNet-18 auf den neuen Datensätzen (Kontext) | 1 × 5 × 5 | 25 |
| Benchmark | alle 16 Modelle, v1-Verfahren, **ein** Job | – |
| Zustandsnorm/PR | 12 Oszillatormodelle × 8 Datensätze × 5 Seeds (Checkpoints) | – |

Die MultiStage-Leiter auf den drei v1-Datensätzen wird **nicht** neu gerechnet, sondern aus
v1 übernommen (gleiches Modell, gleiche LR, gleiches Training).

## 7. Auswertung (vorab festgelegt)

* Je Architektur und Datensatz: Mittelwert ± SD über 5 Seeds, gepaarte Seed-Differenzen mit
  95-%-t-Intervall für die vier Leiterschritte. Primär Macro-AUROC, daneben Accuracy,
  Macro-F1, Balanced Accuracy, NLL.
* **H1:** Effekt und Intervall je Datensatz; Zusammenfassung: Anzahl der Datensätze mit
  Intervall > 0 bzw. < 0 von 8.
* **H2:** je Datensatz Differenz der Leitereffekte zwischen zwei Architekturen mit Welch-
  Intervall (die Seeds sind über Architekturen hinweg unabhängig); dazu der Mittelwert der
  acht Datensatzeffekte je Architektur mit t-Intervall über die Datensätze (n = 8, deskriptiv).
* **H3:** Definitionen wie B2 in `FINAL_PROTOKOLL.md` §10, auf alle drei Architekturen
  angewandt (Patch-HORN: Readout-Variable x_t über die 49 Schritte; Bottleneck und MultiStage:
  über die 8 Schritte).
* Keine Multiplizitätskorrektur; alle Intervalle deskriptiv. Heterogenität über die Datensätze
  wird ausdrücklich berichtet. **Beide möglichen Ausgänge werden berichtet**; ein negatives
  Ergebnis für H1 ist ein Ergebnis.
* Die Auswertung bricht ab, wenn Läufe fehlen, Protokoll-Hashes oder Split-MD5 abweichen.

## 8. Zulässige Aussagen

Nur die, die diese Matrix trägt. Insbesondere: eine Aussage über **Architekturabhängigkeit**
nur, wenn H1 und H2 gestützt sind; eine Aussage über den **Mechanismus** nur, wenn H3 gestützt
ist. Patch-HORN ist absolut deutlich schwächer als MultiStage (v1/P1: 5–7 P Accuracy) — es geht
um den Mechanismus, nicht um Effizienz.
