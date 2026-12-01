# Exploratives Mini-Protokoll `power-1` — Patch-HORN mit Energie-Readout auf MedMNIST

> **Festgelegt am 01.10.2026, vor dem ersten Lauf.** Maschinenlesbar:
> [`analysis/power_run.py`](analysis/power_run.py) (`power-1`, SHA-256 `81fffb7d…`, in jedem Lauf
> gespeichert). Auswertung: [`analysis/power_report.py`](analysis/power_report.py) → `POWER_ERGEBNISSE.md`.
> Branch `pt-power-readout` (von `bvm2027-experiments` @ `4ccfde6`), Worktree `HORN-power`,
> Cluster-Checkout `horn-power`. Das BVM-Protokoll (`FINAL_PROTOKOLL.md`, `…_ERWEITERUNG.md`) und
> `final_protocol.py` bleiben unverändert.

## 1. Offenlegung: explorativ und nachträglich

Der Test wurde **nach** der Auswertung der Erweiterung (`ext-1`: Patch-HORN `dho − inertia` > 0
auf 6 von 8 Datensätzen) und der Seed-Läufe auf EEG/EKG (`seq-1`: dort hebt der `power`-Readout
`dho` deutlich) beschlossen. Er ist **nicht** Teil der eingefrorenen Paper-Matrix. Was er zeigt,
ist explorativ. Frage, Matrix und Auswertung stehen trotzdem vor dem ersten Lauf fest.

Bekannt war vorher: Der alte `energy_based_readout` (v1, momentane Energie) brachte auf CIFAR-10
nichts (0,447 gegen 0,451), ebenso der frequenzselektive `resonance`-Readout (E3/E3b). Auf Bildern
liegt ζ bei 0,2–0,65; die Knoten schwingen also kaum frei. Auf MedMNIST lief nie ein anderer
Readout als der Endzustand.

## 2. Frage

1. Ändert ein Energie-Readout Patch-HORN auf MedMNIST? (`dho_power − dho_last`,
   `inertia_power − inertia_last`)
2. Ändert er den Beitrag der Rückstellkraft? `(dho − inertia)_power − (dho − inertia)_last`
   (Differenz der Differenzen, gepaart über die Seeds)

## 3. Matrix

* **Modelle:** `pt_dho_power`, `pt_inertia_power` = Patch-HORN der Erweiterung
  (`final_protocol._PT`: 32 Knoten, Patch 4, T = 49, eine Kopplungsschicht, GroupNorm 8,
  `hetero_trainable`, `bounded`, implizite Dämpfung), nur `readout="power"`:
  `log(mean_t x_t² + 1e-6)` je Knoten und Patch-Position, dann `h2o` und Mittelung über die
  Positionen. Parameter und Initialisierung sind bei gleichem Seed **bitgleich** mit `readout="last"`
  (`test_horn_v2.py` §12).
* **Vergleich mit `last`:** die vorhandenen Läufe `pt_dho` und `pt_inertia` der Erweiterung
  (`ext-1`, je 8 × 5); sie werden nicht neu gerechnet.
* **Datensätze:** alle 8 der Erweiterung (Blood, Path, OrganA, Derma, OCT, Retina, Tissue, OrganS).
  **Seeds** 1–5.
* **Training, Checkpoint-Regel, Metriken:** unverändert aus der Erweiterung (`final_train`,
  `FP.TRAIN`: 40 Epochen, Batch 512, AdamW, Warmup + Cosine, bfloat16, keine Augmentierung;
  Checkpoint nach Validierungs-Macro-AUROC; Test einmal am besten Checkpoint).
* **LR:** eigene Suche wie in der Erweiterung: PathMNIST-Validierung, Seed 0, Gitter
  {0,003; 0,01; 0,03; 0,1; 0,3}, beste Val-Macro-AUROC, bei Gleichstand höhere Val-Accuracy,
  dann kleinere LR; divergierte scheiden aus, Gitterrand wird vermerkt, nicht nachgesucht
  (`final_jobs.freeze`, nachgebaut in `power_run.freeze`).
* Umfang: 10 Suchläufe und 80 Läufe, ~6,5 GPU-h auf RTX 3080.

## 4. Auswertung (vorab festgelegt, `power_report.py`)

* Primär Test-Macro-AUROC, daneben Accuracy. Je Datensatz Mittelwert ± SD und gepaarte
  Seed-Differenzen mit 95-%-t-Intervall (n = 5) für die vier Vergleiche in `power_run.COMPARISONS`.
* Zusammenfassung je Vergleich: Anzahl der Datensätze mit Intervall > 0 bzw. < 0 von 8, dazu
  der Mittelwert der acht Datensatzeffekte mit t-Intervall über die Datensätze (n = 8,
  deskriptiv), wie H2 der Erweiterung.
* Keine Multiplizitätskorrektur, alle Intervalle deskriptiv. Beide Ausgänge werden berichtet.
* Abbruch, wenn Läufe fehlen, ein Hash (`power-1` bzw. `ext-1`) nicht passt oder die Split-MD5
  eines power-Laufs von der des zugehörigen `last`-Laufs abweicht.

## 5. Zulässige Aussagen

Nur als explorativer Befund, ausdrücklich nachträglich. Kein Ersatz für die Paper-Matrix. Ein
positiver Readout-Effekt auf einzelnen Datensätzen ist kein allgemeiner Vorteil. Eine Aussage zum
Mechanismus (Resonanz auf Bildern) folgt daraus nicht.

---

## 6. Nachtrag nach den Läufen (01.10.2026): Ergebnis und Einordnung

LR-Suche `1827656` (10/10) und Hauptläufe `1827657` (80/80) vollständig; `power_report.py` lief
im strengen Modus ohne Abbruch → [`POWER_ERGEBNISSE.md`](POWER_ERGEBNISSE.md). LR beider
power-Modelle 0,03, im Inneren des Gitters (bei `last`: `pt_dho` 0,1, `pt_inertia` 0,01).

| Test-Macro-AUROC, gepaart über Seeds | > 0 | < 0 | Mittel über 8 Datensätze [95-%-KI] |
|---|---:|---:|---|
| `dho`: power − last | 1 | 4 | −0,04 P [−1,06, +0,99] |
| `inertia`: power − last | 0 | 4 | −1,92 P [−3,59, −0,25] |
| `(dho − inertia)` power − last | 4 | 0 | +1,88 P [+0,10, +3,67] |
| `dho − inertia` mit power | 7 | 0 | +2,63 P [+1,11, +4,14] (zum Vergleich `last`: 6 > 0, 1 < 0) |

* **Der Energie-Readout macht Patch-HORN auf MedMNIST nicht besser.** Für `dho` ist er im Mittel
  gleich und auf Blood, OrganA, OCT und Tissue schlechter (−0,4 bis −1,2 P), besser nur auf
  RetinaMNIST (+2,6 P). Das Nullergebnis auf Bildern ist also kein Artefakt des Readouts.
* Der Beitrag der Rückstellkraft (`dho − inertia`) wird mit `power` größer und einheitlicher
  (7 von 8, keiner negativ). Das liegt aber **fast ganz an der Kontrolle**: `inertia` verliert mit
  `power` bis zu 5,9 P (Tissue), `dho` kaum. Das stützt Claim B2 im Paper-Plan („die
  Rückstellkraft gleicht vor allem die Drift der Inertia-Zelle aus“). Und es zeigt, dass die
  Größe von `dho − inertia` davon abhängt, wie die Kontrolle ausgelesen wird.
* Dasselbe Muster zeigte sich auf den Signalen (`seq-1`), nur schwächer: Dort half `power` auch
  `dho` selbst (+4,6 P Macro-F1 auf Sleep-EDF), hier nicht.
* Accuracy zeigt dasselbe Bild (`dho` power − last: 0 > 0, 3 < 0).
