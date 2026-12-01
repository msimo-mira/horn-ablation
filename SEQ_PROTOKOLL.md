# Protokoll der Seed-Läufe — Folgeprojekt Sequenzen (Sleep-EDF-20, PTB-XL)

> **Eingefroren am 01.10.2026, vor dem ersten Seed-Lauf.** Michael hat die offenen Punkte
> entschieden (§13); die Implementierung (§12) ist eingecheckt und getestet.
> Maschinenlesbar: [`analysis/seq_protocol.py`](analysis/seq_protocol.py), Version `seq-1`,
> **SHA-256 `5754c7c60071a10793899c331c76ce1d376f5987cd6a3c71d2deda3944396770`**. Jeder Seed-Lauf
> speichert ihn, und die Auswertung bricht bei Abweichung ab. Wird doch etwas geändert,
> bekommt das Protokoll eine neue Version mit neuem Hash, und die Läufe werden nicht gemischt.
> Die LRs friert `seq_freeze.py` ein, sobald `lr_v3` vollständig ist (Regel §7).
> Explorative Vorarbeit und Befehle: [`SEQ_EXPERIMENTE.md`](SEQ_EXPERIMENTE.md).
> Die BVM-Protokolle ([`FINAL_PROTOKOLL.md`](FINAL_PROTOKOLL.md),
> [`FINAL_PROTOKOLL_ERWEITERUNG.md`](FINAL_PROTOKOLL_ERWEITERUNG.md)) bleiben unberührt.

## 1. Offenlegung

Das Protokoll entsteht **nach** einem Piloten und einer LR-Suche auf denselben Daten
(Validierung, Seed 0). Das **Testset** wurde in keinem Lauf geladen (`seq_train.py` lädt
es nur mit `--test`) und auch sonst nie angesehen. Beim Schreiben bekannt waren die
Validierungswerte aus `lr_v1` und `lr_v2` (`SEQ_EXPERIMENTE.md` §4b), unter anderem:

| bester Val-Wert, Seed 0, 30 Epochen | Sleep-EDF Macro-F1 `last` / `power` | PTB-XL Macro-AUROC `last` / `power` |
|---|---|---|
| `dho` | 0,713 / 0,756 | 0,896 / 0,917 |
| `inertia` | 0,623 / 0,627 | 0,843 / 0,871 |
| `leaky` | 0,667 / 0,641 | 0,882 / 0,879 |
| `residual` | 0,651 / 0,637 | 0,873 / 0,860 |
| CNN1D | 0,762 | 0,924 |

Die Ergebnisse von `lr_v3` (Job `1827355`, 7 Randfälle) lagen beim Schreiben noch **nicht**
vor. Die LR-Regel (§7) steht damit fest, bevor sie gelesen werden.

Die Hypothesen sind also nicht unabhängig von den Daten formuliert. Unabhängig ist die
Prüfung: neue Seeds (1–5) und ein Testset, das nie verwendet wurde.

## 2. Frage und Hypothesen

**Frage:** Leistet die Rückstellkraft der Dynamik zweiter Ordnung auf Signalen mit natürlicher
Frequenzstruktur (EEG, EKG) einen messbaren Beitrag? Und wie steht HORN dann gegenüber
einer parametergleichen konventionellen 1D-CNN? Auf MedMNIST-Bildern war das nicht so
(BVM v1). Auf der synthetischen Frequenzaufgabe war es so (E24/B3), dort allerdings ohne
Vorteil gegenüber einer gleich großen Conv1D.

* **H1 (primär):** Mit `power`-Readout ist `dho − inertia` (Test-Primärmetrik) > 0, getrennt
  geprüft auf Sleep-EDF-20 und auf PTB-XL.
* **H1b (sekundär):** dasselbe mit `last`-Readout, dem Readout des BVM-Papers.
* **H2 (extern, zweiseitig):** `dho`/`power` − CNN1D. Keine Richtungshypothese. „Gleichauf“
  nur mit Äquivalenzkriterium (§10).

Deskriptiv: die übrigen Leiterschritte (`inertia − leaky`, `leaky − residual`,
`dho − leaky`), der Readout-Effekt `power − last` je Zelle, `dho`/`last` − CNN1D und die
gelernten Frequenzen (§10, C).

**Primärer Readout `power`** (entschieden 01.10.). Grund: Es war auf der Validierung für
`dho` auf beiden Datensätzen die beste HORN-Konfiguration. Das ist eine Modellwahl auf der
Validierung, wie die LR auch, und wird offengelegt. Sie begünstigt `dho` im Vergleich mit
`inertia` möglicherweise leicht: Auch `inertia` bekommt `power`, war dort aber nicht die
Wahl. Das Paper (alle MedMNIST-Läufe) nutzt den Endzustand, also `last`; deshalb H1b.

## 3. Daten

| Datensatz | Signal | Aufgabe | Split | Train / Val / Test | Primärmetrik |
|---|---|---|---|---|---|
| Sleep-EDF-20 | EEG Fpz-Cz, 100 Hz, 30 s (L = 3000) | 5 Stadien, einfach | personenrein, fest (Seed 0): 13 / 3 / 4 Personen | 28.132 / 5.038 / 9.137 | Macro-F1 |
| PTB-XL 1.0.3 | 12 Kanäle, 100 Hz, 10 s (L = 1000) | 5 Superklassen, mehrfach | offizielle Folds 1–8 / 9 / 10 | 17.084 / 2.146 / 2.158 | Macro-AUROC |

* Aufbereitung genau wie in `seq_prepare.py` (Commit `cad1175`). Dateien `sleepedf20.npz`
  (MD5 `23c66ca1…`) und `ptbxl100.npz` (MD5 `fc74176f…`), lokal und in `$WORK/horn-data/seq`
  identisch. Jeder Lauf speichert die MD5, die Auswertung prüft sie.
* Keine Augmentierung, keine Klassengewichtung.
* **Sleep-EDF: Der Test umfasst nur 4 Personen (8 Nächte).** Die Seeds erfassen die
  Trainingsvarianz, nicht die Streuung über Personen. Deshalb werden die Testwerte zusätzlich
  je Person berichtet (deskriptiv).
  Entschieden (01.10.): fester Split. Eine personenweise Kreuzvalidierung
  (Literaturstandard für SC-20, ~5× teurer) wäre ein eigener späterer Block.
* PTB-XL-Rhythmusaufgabe (`ptbxl_rhythm`) gehört nicht zu diesem Protokoll.

## 4. Modelle

| Schlüssel | Modell | Parameter Sleep-EDF / PTB-XL | Linear-MACs je Sequenz |
|---|---|---:|---:|
| `dho`, `inertia`, `leaky`, `residual` × `last`, `power` | `HornSeq`, 128 Knoten, nur `cell` und `readout` verschieden | 17.797 / 19.077 | 25,0 M / 17,9 M |
| `cnn1d` | `CNN1D`, 4 × Conv(k=7)-BN-ReLU-MaxPool(4), Breite 29 / 28 allein nach Parameterzahl | 18.246 / 19.185 | 6,4 M / 4,2 M |

* `HornSeq`: Patchlänge 2 (Sleep-EDF, T = 1500) bzw. 1 (PTB-XL, T = 1000); ω log-verteilt
  über 0,5–15 Hz bzw. 0,5–25 Hz initialisiert; Intrinsics `hetero_trainable`, `bounded`,
  implizite Dämpfung; Zellen unverändert aus `horn_v2`.
* **Leiter:** identische allokierte Parameter und identische Linear-MACs. Nicht gleich sind
  Zustandsspeicher (`dho`/`inertia` 2 × 128 Werte, `leaky`/`residual` 128) und
  gradientenaktive Parameter (`inertia`/`leaky` ohne ω, `residual` ohne ω und γ, je 128
  bzw. 256 Werte). Formulierung wie im Paper: „identische Parameterzahl und identische
  Linear-MACs“.
* **HORN gegen CNN1D:** parametergleich (±3 %), aber HORN hat **~4× mehr Linear-MACs** und
  T sequenzielle Schritte. Das wird genannt.

## 5. Training (für alle Modelle identisch, wie in der LR-Suche)

AdamW, Weight Decay 1e-4, Batch 256, 30 Epochen, Cosine je Epoche auf 0, Gradient-Clipping
1,0, float32, letzter unvollständiger Batch entfällt. Je Seed `s`: Initialisierung
`init_seed = s`, Datenreihenfolge `torch.randperm` mit eigenem Generator, Seed `s`. Gleicher
Seed heißt also gleiche Batches für alle Modelle (gepaartes Design). HornSeq mit CUDA Graph
(bitgleiche Gradienten, `test_seq.py` §9), Evaluation eager, Eval-Batch 1024.

**Neu gegenüber der LR-Suche:** `cudnn.deterministic=True`, `cudnn.benchmark=False` (wie
im BVM-Protokoll). Das betrifft nur die CNN1D-Faltungen. Alle Läufe auf RTX 3080
(Partition `rtx3080`).

## 6. Checkpoint-Regel

Bester Checkpoint = Epoche mit dem **höchsten Validierungswert der Primärmetrik**; bei
Gleichstand die frühere (strikt größer ersetzt). Nicht-endliche Werte zählen nie. Auf diesem
Checkpoint wird **einmal** das Testset ausgewertet. Checkpoint und Test-Logits werden mit
Konfiguration, Commit, Seed und Protokoll-Hash gespeichert
(`$WORK/horn-checkpoints/seq/final/<tag>.pt`, Logits als `.npz`). So lässt sich jede Zahl,
auch je Person, ohne neues Training nachrechnen.

## 7. Learning Rate (Regel vor dem Lesen von `lr_v3` festgelegt)

* Je **Datensatz × Modell × Readout** eine LR aus allen Suchläufen der Phase `lr`
  (`lr_v1`–`lr_v3`, Seed 0, Validierung). Gitter HORN {1e-3, 3e-3, 1e-2, 3e-2, 1e-1},
  CNN1D {3e-4, 1e-3, 3e-3, 1e-2}, jeweils dort ergänzt, wo `lr_v3` die Randfälle erweitert.
* Wählbar sind nur **vollständig gelaufene** Läufe; divergierte scheiden aus. Auswahl:
  höchster Validierungswert der Primärmetrik am besten Checkpoint, bei Gleichstand die
  kleinere LR.
* Liegt die Wahl danach immer noch am Gitterrand, wird das vermerkt (`at_grid_edge`), aber
  **nicht weiter gesucht**.
* Die LR wird **je Datensatz** gewählt, anders als im BVM-Protokoll (dort nur auf PathMNIST).
  Grund: zwei Domänen mit verschiedener Länge (T = 1500 gegen 1000), Kanalzahl und
  Aufgabenart; eine Übertragung wäre hier willkürlich. Die Validierung jedes Datensatzes
  hat damit die LR mitbestimmt. Das wird genannt.
* Eingefroren in `results/seq/frozen/<datensatz>_<modell>_<readout>.json` (exklusiv
  geschrieben, mit allen Kandidaten).

## 8. Seeds und Matrix

Seeds **1–5**; der Such-Seed 0 wird nicht wiederverwendet.

| Block | Inhalt | Läufe | GPU-h (RTX 3080, geschätzt) |
|---|---|---:|---:|
| A | 2 Datensätze × (4 Zellen × 2 Readouts + CNN1D) × 5 Seeds | 90 | ~6 |
| C | gelernte Frequenzen aus den A-Checkpoints (keine neuen Läufe) | – | – |

Phase `final`, Tags `seqfinal_<datensatz>_<modell>[_<readout>]_s<seed>`, Ergebnisse in
`results/seq/final/`. Nichts wird überschrieben, ein vollständiges Ergebnis wird übersprungen.
Läufe starten nur von einem eingecheckten, sauberen Stand.

## 9. Metriken

* **Sleep-EDF:** Macro-F1 (primär), Accuracy, Cohen's κ, Macro-AUROC (One-vs-Rest), F1 je
  Stadium, NLL; zusätzlich alle Testmetriken je Person.
* **PTB-XL:** Macro-AUROC über die 5 Superklassen (primär), AUROC je Klasse, BCE.
* Alle Metriken aus den vollständig gesammelten Logits eines Splits (`metrics.py`, sklearn).

## 10. Auswertung (vor den Läufen festgelegt und eingecheckt)

**A — Leiter und Vergleich.** Je Datensatz und Readout: Mittelwert ± SD über die 5 Seeds und
**gepaarte Seed-Differenzen** mit 95-%-t-Intervall (n = 5, t = 2,776):

1. `dho − inertia` (H1 mit `power`, H1b mit `last`)
2. `inertia − leaky`, `leaky − residual`, `dho − leaky` (deskriptiv)
3. `dho`/`power` − CNN1D (H2), `dho`/`last` − CNN1D (deskriptiv)
4. `power − last` je Zelle (deskriptiv)

* **H1** gilt auf einem Datensatz als gestützt, wenn das Intervall ganz über 0 liegt.
  Berichtet wird je Datensatz, ohne Zusammenfassen über beide. Keine
  Multiplizitätskorrektur; alle Intervalle deskriptiv, wie im BVM-Protokoll.
* **H2 „gleichauf“** nur, wenn das **90-%-Intervall** (zwei einseitige Tests, α = 0,05) der
  gepaarten Differenz ganz in **[−δ, +δ]** liegt, mit **δ = 0,02** (Macro-F1 bzw.
  Macro-AUROC, entschieden 01.10.). δ wurde vor den Seed-Läufen und ohne Testdaten
  festgelegt; die Validierungsabstände aus §1 waren dabei bekannt. Ist das Kriterium nicht
  erfüllt, wird die Differenz mit Intervall berichtet, ohne „gleichauf“.
* **Beide Ausgänge werden berichtet.** Ein negatives Ergebnis für H1 ist ein Ergebnis.
* Die Auswertung bricht ab, wenn Läufe fehlen oder Protokoll-Hash bzw. Daten-MD5 abweichen.

**B — Laufzeit.** Aus jedem Lauf: Trainingszeit je Epoche (synchronisiert) und Peak-VRAM,
alles auf RTX 3080. Berichtet als Median über die Seeds und als Verhältnis HORN/CNN1D.
HornSeq läuft mit, CNN1D ohne CUDA Graph; das wird angegeben, ebenso die Linear-MACs (§4).
Eine eigene Benchmark-Messung wie `final_bench.py` gehört nicht zu diesem Protokoll.

**C — Gelernte Frequenzen (deskriptiv, keine Hypothese).** Für `dho` (beide Readouts): ω
und ζ aller 128 Knoten am besten Checkpoint, umgerechnet in Hz. Berichtet werden das
Histogramm gegen die Initialisierung, der Anteil der Knoten je EEG-Band (δ 0,5–4, θ 4–8,
α 8–12, σ 12–15 Hz) und der Anteil mit ζ < 0,05. Mittel über die Seeds. Das ist eine
Beschreibung, kein Mechanismusnachweis.

## 11. Zulässige Aussagen

* Ein Beitrag der Rückstellkraft auf EEG bzw. EKG **nur** für den Datensatz, auf dem H1
  gestützt ist. „Auf sequenziellen medizinischen Signalen“ allgemein nur, wenn H1 auf beiden
  gestützt ist. Heterogenität wird ausdrücklich berichtet.
* „HORN ist mit einer parametergleichen 1D-CNN gleichauf“ nur bei erfülltem
  Äquivalenzkriterium (§10). Immer zusammen mit der gemessenen Laufzeit und den ~4× MACs.
* Effizienz: Nur die Parameterzahl ist gleich. Keine Aussage über Rechen- oder
  Laufzeiteffizienz zugunsten von HORN.
* **Nicht ohne weitere Evidenz:** Vergleich mit Literaturwerten (andere Splits, Modelle mit
  10²–10³-mal mehr Parametern, z. B. TinySleepNet, xresnet1d101); klinische
  Einsatzfähigkeit; Resonanz als erwiesener Mechanismus (C ist deskriptiv); Übertragbarkeit
  auf andere Personen über die 4 Testpersonen hinaus.

## 12. Implementierung (vor dem Einfrieren eingecheckt und getestet)

1. `analysis/seq_protocol.py`: diese Festlegungen maschinenlesbar, `protocol_sha256()`.
2. `analysis/seq_freeze.py`: LR nach §7 aus `results/seq/lr/` → `results/seq/frozen/`
   (exklusiv, mit allen Kandidaten und `at_grid_edge`). Bricht ab, solange eine Zeile von
   `lr_v1`–`lr_v3` kein Ergebnis hat.
3. `seq_train.py --protocol`: LR aus `frozen/` (Protokoll-Hash muss passen), Training aus
   `seq_protocol.py`, `cudnn.deterministic`, sauberer Arbeitsbaum und Daten-MD5 Pflicht,
   nur Seeds 1–5, kein `--force`, Test am besten Checkpoint. Gespeichert werden Test-Logits
   (mit Personen-IDs), Testwerte je Person, ω/ζ/α je Knoten und Peak-VRAM. Tags
   `seqfinal_*`, Phase `final`. `--smoke` (1 Epoche, 512 Beispiele, Phase `final_smoke`)
   prüft die Strecke.
4. `analysis/seq_report_final.py`: Auswertung genau nach §10 mit Abbruchregeln →
   `SEQ_ERGEBNISSE.md`; `--allow-missing` nur für eine als VORLÄUFIG markierte Zwischensicht.
5. `test_seq.py` §10–§14 prüft: Matrix und Tags, Freeze-Regel (Divergenz, Gleichstand, Rand,
   NaN), t- und Äquivalenzintervall gegen eine Handrechnung, Abbruchregeln und einen
   Auswertungsdurchlauf mit eingepflanztem Effekt. Zusammen 65 Tests ohne GPU, dazu 4 mit GPU.
   Die Protokoll-Strecke lief als Smoke-Test auf der CPU (Sleep-EDF `dho`/`power`, PTB-XL CNN1D).
6. `configs/seq/final.txt` (90 Zeilen) aus `seq_protocol.py lines`.

## 13. Entscheidungen (Michael, 01.10.2026: alle Vorschläge übernommen)

| Punkt | Entscheidung | verworfene Alternative |
|---|---|---|
| Primärer Readout für H1 | `power` (beste HORN-Konfiguration auf der Validierung) | `last` (wie Paper/E24), bleibt als H1b |
| Äquivalenzgrenze δ für H2 | 0,02 | anderer Wert, oder kein Äquivalenztest |
| Sleep-EDF-Split | fest 13/3/4, Ergebnisse je Person deskriptiv | personenweise Kreuzvalidierung (~5× teurer) |
| Umfang | Block A (90 Läufe, ~6 GPU-h) | zusätzlich CNN1D-Skalierungskurve (½× und 2× Parameter, wie B3) |
| Epochen | 30 wie in der LR-Suche | mehr Epochen, dann aber neue LR-Suche |
