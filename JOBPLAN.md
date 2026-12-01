# Jobplan der finalen Runde

> Erzeugt von `analysis/final_jobs.py plan`. Protokoll-SHA-256 v1 `6a3b5e94c1398139…`, Erweiterung `fd4ce055667117e4…`. Eine Zeile je Lauf, in Abarbeitungsreihenfolge: [`analysis/final/jobplan.csv`](analysis/final/jobplan.csv).
> Laufzeiten: gemessen im GPU-Smoke-Test auf RTX 3080 (`analysis/final/timing.json`), je Lauf 40 × (Epoche + Validierung) + 0,7 min für Laden, Audit, Test, Checkpoint.

## Ausführung

`scripts/final_submit.sh` schickt **8 Worker** (SLURM-Array `fworker`, je eine RTX 3080, Zeitlimit 4 h, `--signal=TERM@180`). Jeder Worker nimmt die erste lauffähige Einheit aus der Liste unten (Sperrdatei je Lauf), bis nichts mehr übrig ist. Reihenfolge: Smoke-Gate → LR-Suche → finale Läufe Priorität A **seed-weise** (Seed 1 für alle Modelle und Datensätze, dann Seed 2 …) → Benchmark → Priorität B. Ein Lauf startet nur, wenn seine geschätzte Laufzeit × 1,5 noch ins Zeitlimit passt. Abgebrochene Läufe hinterlassen kein Ergebnis und werden vom nächsten Worker neu gerechnet; ein erneutes `final_submit.sh` setzt einfach fort.

| Einheit | Priorität | Läufe | GPU-Zeit (geschätzt) | abhängig von |
|---|---|---:|---:|---|
| LR-Suche | A | 75 | 4.62 h | Smoke-Gate |
| LR-Suche | B | 4 | 0.53 h | Smoke-Gate |
| final | A | 600 | 24.73 h | LR-Suche … |
| Benchmark | A | 1 | 0.67 h | Smoke-Gate |
| final | B | 40 | 3.37 h | LR-Suche … |
| Synthetik-Suche | B | 36 | 0.60 h | Smoke-Gate |
| Synthetik final | B | 45 | 0.75 h | Synthetik-Suche … |
| Zustandsnorm/PR | B | 1 | 0.25 h | alle … |
| Benchmark (Erweiterung) | A | 1 | 1.00 h | Smoke-Gate |
| Zustandsnorm/PR (Erweiterung) | B | 1 | 0.50 h | alle … |
| **gesamt** | | **804** | **37.0 h** (davon A: 31.0 h) | |

Bei 8 gleichzeitig laufenden Workern ≈ 4.6 h Rechenzeit; die eigentliche Unbekannte ist die Wartezeit in der Warteschlange (siehe `squeue --start`).

