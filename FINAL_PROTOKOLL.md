# Finales Protokoll — BVM 2027

> **Eingefroren am 25.09.2026, vor dem ersten finalen Lauf.** Results Freeze: 28.09.2026.
> Maschinenlesbar: [`analysis/final_protocol.py`](analysis/final_protocol.py) — jeder finale
> Lauf speichert dessen SHA-256 (`protocol_sha256`), die Auswertung mischt keine Läufe
> aus verschiedenen Protokollen. Architekturdetails:
> [`FINAL_KONFIGURATION.md`](FINAL_KONFIGURATION.md). Jobs: [`JOBPLAN.md`](JOBPLAN.md).

## 1. Grundsätze

1. Die Architektur- und Hyperparametersuche ist **beendet**. Alles bis E31 ist explorativ.
2. Ab dem ersten finalen Lauf wird **keine Entscheidung anhand eines Testsets** getroffen.
   Die Hyperparametersuche lädt das Testset nicht einmal (`load_dataset(with_test=False)`).
3. Hyperparameter werden **nur auf der Validierung** bestimmt und dann je Architektur
   eingefroren (`results/final/frozen/<modell>.json`).
4. Alle finalen Testresultate werden **gemeinsam** ausgewertet, nachdem die Matrix
   vollständig ist.
5. Nichts wird überschrieben: finale Läufe heißen `final_*`, schreiben nach
   `results/final/`, tragen `schema_version = horn-final-result-1`, und ein vorhandenes
   vollständiges Ergebnis wird übersprungen, nie ersetzt. Alte Resultate bleiben unverändert.
6. Finale Läufe starten nur von einem **eingecheckten, sauberen** Stand (der Commit steht
   in jedem Ergebnis).

## 2. Daten

| Datensatz | Rolle | Kanäle | Klassen | Train / Val / Test | Spiegeln erlaubt |
|---|---|---:|---:|---|---|
| PathMNIST | Hauptdatensatz **und Development-Datensatz** (LR-Suche) | 3 | 9 | 89.996 / 10.004 / 7.180 | – |
| BloodMNIST | zweite Modalität | 3 | 8 | 11.959 / 1.712 / 3.421 | – |
| OrganAMNIST | dritte Modalität, Graustufen-CT | 1 | 11 | 34.561 / 6.491 / 17.778 | **nein** |

* Offizielle MedMNIST-v2-Splits, 28 × 28, Normalisierung (x/255 − 0,5)/0,5.
* **Keine Augmentierung** (`augment="none"`) — für alle Modelle, also trivial auch keine auf
  Validierung und Test und keine Spiegelung bei OrganAMNIST/OrganSMNIST.
* Jeder Lauf speichert MD5 der npz-Datei (gegen `medmnist.INFO` geprüft) und MD5 je Split;
  die Auswertung prüft, dass alle Modelle dieselben Splits hatten.
* PathMNIST ist zugleich Development-Datensatz: die LR wurde dort auf der **Validierung**
  gewählt. Das Testset bleibt unberührt, aber die PathMNIST-Ergebnisse sind in Bezug auf
  die LR-Wahl nicht ganz so unabhängig wie Blood/OrganA. Das wird im Paper genannt.

## 3. Modelle

| Schlüssel | Modell | Parameter (Path) | Zweck |
|---|---|---:|---|
| `ms_dho` | MultiStage, `width=12, stages=3, stage_steps=(8,0,0), coupling="separable", alloc_unused_stages=False, cell="dho"` | 14.205 | primäres HORN |
| `ms_inertia` | dieselbe Architektur, `cell="inertia"` | 14.205 | 2. Ordnung ohne Rückstellkraft |
| `ms_leaky` | dieselbe Architektur, `cell="leaky"` | 14.205 | 1. Ordnung mit Leck |
| `ms_residual` | dieselbe Architektur, `cell="residual"` | 14.205 | 1. Ordnung ohne Leck |
| `tinycnn12` | TinyCNN `width=12, stages=3, blocks_per_stage=1` | 13.893 | CNN, ungefähr parametergleich |
| `tinycnn14` | TinyCNN `width=14` | 18.727 | CNN, oberer Stützpunkt |
| `resnet20w4` | ResNetSmall `depth=20, width=4` | 17.517 | kompakte Residual-Baseline |
| `resnet18` | ResNetSmall `depth=18, width=64` | 11.173.449 | große Kontextreferenz, **nicht parametergleich** |

**Breite des ResNet-20 allein nach Parameterzahl:** Breite 3 → 9.978 (−30 %), Breite 4 →
17.517 (+23 %), Breite 5 → 27.164. Gewählt: 4 (kleinste mittlere relative Abweichung über
die drei Datensätze). Strukturell unkritisch (Stufen 4/8/16 Kanäle, BatchNorm, Batch 512).

**Mechanistische Leiter.** Die vier MultiStage-Varianten unterscheiden sich **nur** in
der Zelle. Gleich sind: allokierte Parameter, Conv/Linear-MACs (2,85 M je Bild). **Nicht**
gleich sind:

* Zustandsspeicher: `dho`/`inertia` 2 × 12 × 28 × 28 = 18.816 Werte je Bild, `leaky`/`residual` 9.408.
* elementweise Operationen je Schritt (gezählte Ausgabeelemente aller Nicht-Conv-Operationen
  je Bild: 1,09 M / 0,87 M / 0,72 M / 0,64 M).
* gradientenaktive Parameter: `inertia` und `leaky` nutzen ω nicht (12 Parameter ohne
  Gradient), `residual` weder ω noch γ (24). Sie bleiben im Budget, weil die Vorgabe
  „nur `cell` ändern“ lautet; das sind < 0,2 %.

Formulierung im Paper deshalb: **„identische Parameterzahl und identische Conv/Linear-MACs“**,
nicht „gleicher Rechenaufwand“.

## 4. Training (für alle Modelle identisch)

AdamW, Weight Decay 1e-4, Batch 512, 40 Epochen, linearer Warmup über 5 % der Schritte,
danach Cosine auf 0 (je Optimierer-Schritt), Gradient-Clipping 1,0, bfloat16-Autocast im
Training, Evaluation in float32, keine Augmentierung, dieselben Seeds 1–5, derselbe
Datenstrom je Seed (`torch.randperm` mit Seed-Generator). `cudnn.deterministic=True`,
`cudnn.benchmark=False`. Alles wie im bisherigen Gerüst (`train.run`), damit die finalen
Läufe mit E1–E31 vergleichbar bleiben.

## 5. Checkpoint-Regel (vor den Läufen festgelegt)

Bester Checkpoint = Epoche mit der **höchsten Validierungs-Macro-AUROC**; bei Gleichstand
die frühere (strikt größer ersetzt). Nicht-endliche Werte zählen nie. Auf diesem
Checkpoint wird **einmal** das Testset ausgewertet. Der Checkpoint wird mit Konfiguration,
Commit, Seed und Protokoll-Hash gespeichert (`$WORK/horn-checkpoints/final/<tag>.pt`), sodass
jede Zahl ohne Retraining nachgerechnet werden kann.

## 6. Hyperparameterprotokoll

* Nur die Learning Rate wird gesucht, nur auf PathMNIST, nur mit dem **Development-Seed 0**
  (keiner der finalen Seeds — so wiederholt kein finaler Lauf einen Suchlauf).
* Gitter, für alle kompakten Modelle identisch: **{0,003; 0,01; 0,03; 0,1; 0,3}**.
  ResNet-18: **{0,0003; 0,001; 0,003; 0,01}**.
* Volles Trainingsprotokoll (40 Epochen) und dieselbe Checkpoint-Regel.
* Auswahl: höchste Validierungs-Macro-AUROC am besten Checkpoint; Gleichstand → höhere
  Validierungs-Accuracy, dann kleinere LR. Divergierte Läufe scheiden aus.
* Liegt die Wahl am Gitterrand, wird das vermerkt (`at_grid_edge`), aber **nicht**
  nachgesucht.
* Die gewählte LR gilt unverändert für BloodMNIST, PathMNIST und OrganAMNIST. Keine
  datensatzspezifische Nachoptimierung.
* **Vorhandene LRs werden nicht übernommen:** alle bisherigen Suchen liefen mit anderem
  Checkpoint-Kriterium (Validierungs-Accuracy), meist 20 Epochen, je Datensatz und teils
  mit toten Parametern — keine erfüllt „dieselbe Architektur, derselbe Datensatz, dasselbe
  Protokoll, dieselbe Checkpoint-Metrik“.

## 7. Metriken

Aus den vollständig gesammelten Logits eines Splits, also unabhängig von der Batchaufteilung
(`analysis/metrics.py`, 59 Tests in `analysis/test_final.py`):

| Metrik | Definition |
|---|---|
| **Macro-AUROC** (primär) | `sklearn.metrics.roc_auc_score` je Klasse One-vs-Rest, ungewichtet gemittelt; identisch mit `multi_class="ovr", average="macro"`. Gleichstände per Mittelrang. Fehlt eine Klasse im Split, wird über die definierten gemittelt und `auroc_classes_defined` gespeichert. |
| Accuracy | Anteil richtiger argmax-Vorhersagen |
| Macro-F1 | `f1_score(average="macro", zero_division=0)` über alle Klassen |
| Balanced Accuracy | Mittel der Recalls über die im Split vertretenen Klassen |
| NLL | mittlere Kreuzentropie aus den Logits (float64) |
| Early-AULC | Mittel der Validierungs-AUROC über die Epochen 1–20, nur deskriptiv |

**Korrektur gegenüber E1–E31:** die alte AUROC rechnete Ränge mit `argsort(argsort)` und
behandelte Gleichstände falsch. Finale Läufe speichern zusätzlich
`macro_auroc_legacy_argsort`, damit sich die Größe des Fehlers beziffern lässt.

## 8. Effizienz

* **Primär:** gemessene Laufzeit und Speicher (`analysis/final_bench.py`): ein GPU-Typ
  (RTX 3080), Batch 1 und 64, Inferenz (float32 und bfloat16) und Trainingsschritt
  getrennt, 25 Aufwärmdurchläufe, 200 bzw. 100 Wiederholungen je Runde mit CUDA-Events
  und `synchronize`, drei verschränkte Runden, Median und IQR, ms je Bild, Bilder je
  Sekunde, Peak-Speicher über dem Grundbedarf (`reset_peak_memory_stats`).
* **Ergänzend:** `analytic_conv_linear_macs` (Hooks auf Conv/Linear, jeder Aufruf) —
  **kein** vollständiges Maß des Rechenaufwands. `profiled_supported_flops`
  (`torch.utils.flop_counter`) — zählt nur unterstützte Operationen. „Elementweise
  Ausgaben“ als grobe Größe für den Rest.
* Je Lauf zusätzlich: Trainingszeit (synchronisiert), Peak-VRAM im Training (einschließlich
  des auf der GPU liegenden Datensatzes; der Anteil ohne Datensatz wird mitgespeichert),
  eine Kurzmessung der Inferenzlatenz.

## 9. Experimentmatrix

| Block | Inhalt | Läufe | Status |
|---|---|---:|---|
| A1 | E30 auf 5 Seeds | 8 | **erledigt 22.09.** (altes Protokoll, CIFAR-10; explorativ) |
| A2 | TissueMNIST dho/leaky Seed 3 | 2 | **erledigt 22.09.** (altes Protokoll; explorativ) |
| HP | LR-Suche, 8 Modelle, PathMNIST, Seed 0 | 39 | vor A3/A4/B1 |
| A3 | 6 Modelle × 3 Datensätze × 5 Seeds | 90 | Welle 1: dho, inertia, leaky, TinyCNN-12; Welle 2: residual, TinyCNN-14 |
| A4 | ResNet-20 (w=4) × 3 × 5 | 15 | |
| B1 | ResNet-18 × 3 × 5 | 15 | nach A |
| B2 | Zustandsnorm/PR auf den A3-Checkpoints | – | nach A3 |
| B3 | Synthetik: 3 HORN-Zellen + 6 Conv1D-Breiten, LR-Suche + 5 Seeds | 36 + 45 | nach A |
| Bench | Laufzeit/Speicher aller 8 Modelle | – | unabhängig |

## 10. Auswertung

Je Datensatz Mittelwert ± Standardabweichung über 5 Seeds und **gepaarte Seed-Differenzen**
mit 95-%-t-Intervall (n = 5, t = 2,776) für:

1. `dho − inertia` — Rückstellkraft innerhalb der 2. Ordnung
2. `inertia − leaky` — zweite Zustandsvariable ohne Rückstellkraft
3. `leaky − residual` — das Leck
4. `dho − TinyCNN-12` — ungefähr parametergleich
5. `dho − TinyCNN-14` — oberer CNN-Stützpunkt
6. `dho − ResNet-20` — kompakte Residualarchitektur

Primär Macro-AUROC, daneben Accuracy, Macro-F1, Balanced Accuracy, NLL. 6 Vergleiche × 3
Datensätze ohne Multiplizitätskorrektur — die Intervalle werden **deskriptiv** berichtet.
**Heterogenität über die Datensätze wird ausdrücklich berichtet**; ein einzelnes
signifikantes Ergebnis wird nicht als universeller Vorteil formuliert. Die Auswertung
bricht ab, wenn Läufe fehlen, Protokoll-Hashes oder Split-MD5 abweichen.

### B2 — Zustandsnorm und Participation Ratio (Definitionen vorab)

Modelle `ms_dho`, `ms_inertia`, `ms_leaky` (+ `ms_residual`), alle drei Datensätze, Seeds 1–5,
jeweils der beste Checkpoint. Bilder: die **ersten 2.000** des offiziellen Testsplits
(Index 0–1999), keine Auswahl. Schicht: Oszillatorblock Stufe 0, Readout-Variable x_t,
t = 1..8, float32. `rms_t` = √(Mittel von x_t² über Bilder, Kanäle, Orte);
`growth = rms_8/rms_1`; `pr_cov` = (Σλ)²/Σλ² der Eigenwerte der 12 × 12-Kanalkovarianz von x_8
über alle (Bild, Ort)-Paare (primär); `pr_var` wie in E18 mit Kanalvarianzen. Gepaarte
Differenzen `dho − inertia`, `inertia − leaky`, `dho − leaky`.

### B3 — Synthetischer Frequenztest mit Conv1D-Skalierung

Aufgabe wie E24. Train 20.000 (Seed 0), **Validierung 4.000 (Seed 2, neu)**, Test 4.000
(Seed 1, wie E24). HORN `dho`/`inertia`/`leaky` mit je 1.480 Parametern; Conv1D-Breiten
allein nach Parameterzahl: 5 / 7 / 10 / 15 / 22 / 32 → 1.548 / 2.864 / 5.588 / 12.128 /
25.484 / 53.064. 30 Epochen, Batch 1.024, AdamW, Cosine, float32. LR je Modell aus
{1e-3; 3e-3; 1e-2; 3e-2} mit Seed 0 auf der Validierung; Checkpoint nach
**Validierungs-Accuracy** (balancierte Klassen, Accuracy ist hier der Endpunkt). Seeds
1–5. Berichtet: Accuracy mit 95-%-KI, Parameter, reale Trainingszeit, Pareto-Kurve.
**Bis dahin wird „36× parametereffizienter“ nicht verwendet.**

## 11. Zulässige Aussagen

Zielaussage: *Eine kontrollierte Ablation zeigt, dass die Rückstellkraft einer Dynamik
zweiter Ordnung einen messbaren Beitrag leisten kann. Auf medizinischen Bilddatensätzen
sind die Effekte positiv, aber heterogen. HORN ist hinsichtlich der Parameterzahl
konkurrenzfähig, erkauft dies jedoch mit mehr sequenzieller Berechnung und höherer realer
Laufzeit.* — gilt nur, soweit die finale Matrix sie trägt.

Zulässig ergänzend: *Auf einer synthetischen Aufgabe mit labeltragender
Frequenzinformation kann die DHO-Dynamik diese Information erfolgreich nutzen.*

**Nicht ohne zusätzliche Evidenz:** allgemeine Recheneffizienz, allgemeine
Laufzeiteffizienz, allgemeine Robustheit, 36-fache Parametereffizienz, klinische
Einsatzfähigkeit, Resonanz als erwiesener Mechanismus auf medizinischen Bildern.

Alte Abbildungen mit 3 Seeds, toten Parametern oder „36×“ werden nicht weiterverwendet;
Paper-Abbildungen entstehen erst aus der eingefrorenen Matrix.

## 12. Abweichungen vom Auftrag vom 25.09.

| Punkt | Abweichung | Grund |
|---|---|---|
| LR-Gitter | um 0,003 (kompakt) bzw. 0,0003 (ResNet-18) erweitert | Regel „Gitterränder prüfen“; ResNet-18 lag auf PathMNIST bisher am unteren Rand (0,001) |
| Dev-Seed | 0 statt eines der Seeds 1–5 | kein finaler Lauf soll einen Suchlauf wiederholen |
| A1, A2 | nicht neu gerechnet | lagen seit 22.09. fertig auf dem Cluster; altes Protokoll, deshalb explorativ |
| ResNet-20 | +23 % Parameter gegenüber HORN | nächstliegende ganzzahlige Breite (Breite 3: −30 %) |
| B1 | 5 statt mindestens 3 Seeds | die Rechenzeit reicht (≈ 1,5 GPU-h) |
| B3 | Checkpoint nach Validierungs-Accuracy | Accuracy ist dort der Endpunkt, Klassen balanciert |
| Kontrollen | 12 bzw. 24 ungenutzte Intrinsics bleiben im Budget | Vorgabe „nur `cell` ändern“; ausgewiesen als gradientenaktive Parameter |
| Runde 5 / E31 | nicht neu gerechnet | Architektursuche beendet; E31 bleibt offen (→ Backlog) |
