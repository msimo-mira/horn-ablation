"""Auswertung des explorativen Tests ``power-1`` nach POWER_PROTOKOLL.md §4 -> POWER_ERGEBNISSE.md.

Vor dem ersten Lauf eingecheckt.  Vergleicht die power-Laeufe (``results/power/main``) mit den
vorhandenen ``last``-Laeufen der Erweiterung (``results/final/main/final_pt_*``), gepaart ueber
die Seeds.  Bricht ab bei fehlenden Laeufen, falschem Hash oder abweichender Split-MD5.

    python analysis/power_report.py
    python analysis/power_report.py --allow-missing      # VORLAEUFIG
"""
from __future__ import annotations

import argparse, json, math, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import power_run as PR  # noqa: E402  (traegt die power-Modelle ein; Hashes s. dort)
import final_protocol as FP  # noqa: E402
import final_train as FT  # noqa: E402
from paths import RESULTS, ROOT  # noqa: E402

OUT = ROOT / "POWER_ERGEBNISSE.md"
METRICS = ("macro_auroc", "accuracy")
NAMES = {"pt_dho": "dho last", "pt_inertia": "inertia last",
         "pt_dho_power": "dho power", "pt_inertia_power": "inertia power"}


def t_ci(d, conf=0.95):
    from scipy.stats import t
    d = np.asarray(d, float)
    n = len(d)
    if n < 2:
        return n, float(d.mean()) if n else math.nan, math.nan, math.nan
    h = t.ppf(0.5 + conf / 2, n - 1) * d.std(ddof=1) / math.sqrt(n)
    return n, float(d.mean()), float(d.mean() - h), float(d.mean() + h)


def load():
    runs, bad = {}, []
    for c in PR.CELLS:
        for ds in PR.DATASETS:
            for s in FP.SEEDS:
                ref = RESULTS / "final" / "main" / f"final_pt_{c}_{ds}_s{s}.json"
                st, r = FT.result_state(ref)
                if st != "complete":
                    bad.append(f"last fehlt: {ref.name}")
                elif r["protocol_sha256"] != PR.EXT_SHA256:
                    bad.append(f"{ref.name}: nicht ext-1")
                else:
                    runs[(f"pt_{c}", ds, s)] = r
                mk = f"pt_{c}_power"
                p = PR.DIRS["main"] / f"{PR.main_tag(mk, ds, s)}.json"
                st, r = FT.result_state(p)
                if st != "complete":
                    bad.append(f"power fehlt: {p.name} ({st})")
                    continue
                if r["protocol_sha256"] != PR.sha256():
                    bad.append(f"{p.name}: nicht power-1")
                if (r["environment"].get("git") or {}).get("dirty"):
                    bad.append(f"{p.name}: Arbeitsbaum war nicht sauber")
                lr_ = runs.get((f"pt_{c}", ds, s))
                if lr_ and lr_["dataset"].get("split_md5") != r["dataset"].get("split_md5"):
                    bad.append(f"{p.name}: Split-MD5 weicht vom last-Lauf ab")
                runs[(mk, ds, s)] = r
    return runs, bad


def val(runs, mk, ds, metric):
    return {s: runs[(mk, ds, s)]["test"][metric] for s in FP.SEEDS if (mk, ds, s) in runs
            and math.isfinite(runs[(mk, ds, s)]["test"].get(metric, math.nan))}


def diff(runs, comp, ds, metric):
    a, b = comp[0], comp[1]
    if isinstance(a, tuple):                      # Differenz der Differenzen
        va, vb = val(runs, a[0], ds, metric), val(runs, a[1], ds, metric)
        wa, wb = val(runs, b[0], ds, metric), val(runs, b[1], ds, metric)
        seeds = sorted(set(va) & set(vb) & set(wa) & set(wb))
        return [(va[s] - vb[s]) - (wa[s] - wb[s]) for s in seeds]
    va, vb = val(runs, a, ds, metric), val(runs, b, ds, metric)
    return [va[s] - vb[s] for s in sorted(set(va) & set(vb))]


def label(comp):
    a, b, role = comp
    if isinstance(a, tuple):
        return f"({NAMES[a[0]]} − {NAMES[a[1]]}) − ({NAMES[b[0]]} − {NAMES[b[1]]})"
    return f"{NAMES[a]} − {NAMES[b]}"


def f3(x):
    return "–" if x is None or not math.isfinite(x) else f"{x:+.4f}".replace(".", ",")


def report(runs, preliminary):
    L = ["# Ergebnisse des explorativen Tests `power-1` — Patch-HORN mit Energie-Readout\n",
         f"> Erzeugt von `analysis/power_report.py` nach `POWER_PROTOKOLL.md` §4. Protokoll "
         f"`{PR.VERSION}` (`{PR.sha256()[:12]}…`), Vergleich mit `ext-1` (`{PR.EXT_SHA256[:12]}…`). "
         "**Explorativ, nachträglich beschlossen.**"
         + (" **VORLÄUFIG: Läufe fehlen oder Prüfungen schlagen fehl.**" if preliminary else ""), ""]
    fz = {mk: json.loads((PR.DIRS["frozen"] / f"{mk}.json").read_text(encoding="utf-8"))
          for mk in PR.MODELS if (PR.DIRS["frozen"] / f"{mk}.json").exists()}
    if fz:
        L.append("LR (PathMNIST-Validierung, Seed 0): " + "; ".join(
            f"`{mk}` {v['lr']:g}" + (" (Gitterrand)" if v["at_grid_edge"] else "") for mk, v in fz.items())
            + ". Zum Vergleich `last`: `pt_dho` 0,1, `pt_inertia` 0,01.\n")
    for metric in METRICS:
        L.append(f"## Test-{metric}\n")
        L.append("| Datensatz | " + " | ".join(NAMES.values()) + " |")
        L.append("|---|" + "---:|" * len(NAMES))
        for ds in PR.DATASETS:
            cells = []
            for mk in NAMES:
                v = np.array(list(val(runs, mk, ds, metric).values()))
                cells.append(f"{v.mean():.4f} ± {v.std(ddof=1):.4f}".replace(".", ",") if len(v) > 1 else "–")
            L.append(f"| {ds} | " + " | ".join(cells) + " |")
        L.append("")
        summary = []
        for comp in PR.COMPARISONS:
            L.append(f"### {label(comp)} — {comp[2]}\n")
            L.append("| Datensatz | n | Differenz | 95-%-KI | Einordnung |")
            L.append("|---|---:|---:|---|---|")
            effects, pos, neg = [], 0, 0
            for ds in PR.DATASETS:
                n, mu, lo, hi = t_ci(diff(runs, comp, ds, metric))
                tag = "> 0" if lo > 0 else ("< 0" if hi < 0 else "n.s.")
                pos += lo > 0; neg += hi < 0
                if n >= 2:
                    effects.append(mu)
                L.append(f"| {ds} | {n} | {f3(mu)} | [{f3(lo)}, {f3(hi)}] | {tag} |")
            n8, m8, lo8, hi8 = t_ci(effects)
            summary.append((label(comp), pos, neg, len(effects), m8, lo8, hi8))
            L.append("")
        L.append(f"### Zusammenfassung über die Datensätze (Test-{metric})\n")
        L.append("| Vergleich | Intervall > 0 | Intervall < 0 | Mittel der Datensatzeffekte [95-%-KI, n = Datensätze] |")
        L.append("|---|---:|---:|---|")
        for lab, pos, neg, n, m, lo, hi in summary:
            L.append(f"| {lab} | {pos} von {n} | {neg} von {n} | {f3(m)} [{f3(lo)}, {f3(hi)}] |")
        L.append("")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-missing", action="store_true")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    runs, bad = load()
    if bad and not a.allow_missing:
        print(f"{len(bad)} Probleme -- keine Auswertung (--allow-missing für eine vorläufige):")
        print("\n".join("  " + b for b in bad[:30]))
        raise SystemExit(1)
    text = report(runs, preliminary=bool(bad))
    OUT.write_text(text, encoding="utf-8")
    print(text)
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
