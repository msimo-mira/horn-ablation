"""Auswertung der Seed-Laeufe genau nach SEQ_PROTOKOLL.md §10 -> SEQ_ERGEBNISSE.md.

Vor dem ersten Seed-Lauf eingecheckt.  Bricht ab, wenn Laeufe fehlen, nicht vollstaendig
sind oder Protokoll-Hash, Schema, Daten-MD5 bzw. sauberer Arbeitsbaum nicht stimmen.
``--allow-missing`` wertet aus, was da ist, und markiert alles als VORLAEUFIG.

    python analysis/seq_report_final.py
    python analysis/seq_report_final.py --allow-missing
"""
from __future__ import annotations

import argparse, json, math, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import seq_protocol as SP  # noqa: E402
from paths import RESULTS, ROOT  # noqa: E402

FINAL = RESULTS / "seq" / "final"
OUT = ROOT / "SEQ_ERGEBNISSE.md"


# ============================================================================ Statistik
def t_quantile(p: float, df: int) -> float:
    from scipy.stats import t
    return float(t.ppf(p, df))


def paired_ci(a: list[float], b: list[float], conf: float):
    """Gepaarte Differenzen a - b: (n, Mittel, untere, obere Grenze) des t-Intervalls."""
    d = np.asarray(a, float) - np.asarray(b, float)
    n = len(d)
    if n < 2:
        return n, float(d.mean()) if n else math.nan, math.nan, math.nan
    half = t_quantile(0.5 + conf / 2, n - 1) * d.std(ddof=1) / math.sqrt(n)
    return n, float(d.mean()), float(d.mean() - half), float(d.mean() + half)


def verdict(kind: str, lo95: float, hi95: float, lo90: float, hi90: float) -> str:
    if kind in ("H1", "H1b"):
        return "gestützt" if lo95 > 0 else ("umgekehrt" if hi95 < 0 else "nicht gestützt")
    if kind == "H2":
        d = SP.EQUIVALENCE["delta"]
        if -d <= lo90 and hi90 <= d:
            return f"gleichauf (90-%-KI in ±{d:g})"
        return ("HORN besser" if lo95 > 0 else "CNN1D besser" if hi95 < 0 else "Unterschied offen") \
            + f", nicht äquivalent (±{d:g})"
    return "Intervall > 0" if lo95 > 0 else ("Intervall < 0" if hi95 < 0 else "n.s.")


# ============================================================================== Daten
def load_runs():
    runs = {}
    for f in sorted(FINAL.glob("*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        runs[(r["config"]["dataset"], r.get("model_key"), r["config"]["seed"])] = r
    return runs


def problems(runs: dict) -> list[str]:
    """Alles, was gegen §10 (Abbruchregeln) spricht.  Leer = auswertbar."""
    out, sha = [], SP.protocol_sha256()
    for key in SP.expected_runs():
        r = runs.get(key)
        tag = SP.final_tag(*key)
        if r is None:
            out.append(f"fehlt: {tag}"); continue
        if r.get("status") != "complete":
            out.append(f"{tag}: status {r.get('status')}")
        if r.get("schema_version") != SP.SCHEMA_VERSION:
            out.append(f"{tag}: Schema {r.get('schema_version')}")
        if r.get("protocol_sha256") != sha:
            out.append(f"{tag}: anderer Protokoll-Hash")
        if r["dataset"]["file_md5"] != SP.DATASETS[key[0]]["file_md5"]:
            out.append(f"{tag}: Daten-MD5 weicht ab")
        if (r["environment"].get("git") or {}).get("dirty"):
            out.append(f"{tag}: Arbeitsbaum war nicht sauber")
        if (r["config"].get("protocol") or {}).get("smoke"):
            out.append(f"{tag}: Smoke-Lauf")
        if "test" not in r:
            out.append(f"{tag}: kein Testergebnis")
    extra = set(runs) - set(SP.expected_runs())
    out += [f"nicht im Protokoll: {k}" for k in sorted(extra, key=str)]
    return out


def values(runs, ds, mk, metric, split="test"):
    """{seed: Wert} fuer vorhandene, vollstaendige Laeufe."""
    out = {}
    for s in SP.SEEDS:
        r = runs.get((ds, mk, s))
        if r is not None and r.get("status") == "complete" and split in r:
            v = r[split].get(metric)
            if v is not None:
                out[s] = v
    return out


def fmt(x, nd=3):
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}".replace(".", ",")


def ms(v: dict):
    a = np.array(list(v.values()), float)
    if len(a) == 0:
        return "–"
    return f"{fmt(a.mean())} ± {fmt(a.std(ddof=1) if len(a) > 1 else math.nan)}"


# ============================================================================ Bericht
def report(runs, preliminary: bool) -> str:
    L = []
    L.append("# Ergebnisse der Seed-Läufe — Folgeprojekt Sequenzen\n")
    L.append(f"> Erzeugt von `analysis/seq_report_final.py` nach `SEQ_PROTOKOLL.md` §10, "
             f"Protokoll `{SP.PROTOCOL_VERSION}` (SHA-256 `{SP.protocol_sha256()[:12]}…`). "
             f"{len(runs)} von {len(SP.expected_runs())} Läufen."
             + (" **VORLÄUFIG: Läufe fehlen oder verletzen die Abbruchregeln.**" if preliminary else ""))
    commits = sorted({(r["environment"].get("git") or {}).get("commit", "?")[:7] for r in runs.values()})
    gpus = sorted({str(r["environment"].get("gpu_name")) for r in runs.values()})
    L.append(f"> Commits: {', '.join(commits)}; GPU: {', '.join(gpus)}.\n")

    for ds, dspec in SP.DATASETS.items():
        prim = dspec["primary"]
        L.append(f"## {ds}\n")
        L.append(f"### Test, Mittel ± SD über Seeds {SP.SEEDS[0]}–{SP.SEEDS[-1]}\n")
        head = ["Modell", "n", f"**{prim}**", *dspec["secondary"], "LR", "Params", "s/Epoche", "VRAM GB"]
        L.append("| " + " | ".join(head) + " |")
        L.append("|---|---:|" + "---:|" * (len(head) - 2))
        for mk in SP.MODELS:
            rs = [runs[(ds, mk, s)] for s in SP.SEEDS if (ds, mk, s) in runs]
            v = values(runs, ds, mk, prim)
            cells = [f"`{mk}`", str(len(v)), ms(v)] + [ms(values(runs, ds, mk, m))
                                                       for m in dspec["secondary"]]
            if rs:
                ep = [r["training"]["epoch_s_median"] for r in rs if r["training"].get("epoch_s_median")]
                vr = [r["training"]["peak_vram_gb"] for r in rs if r["training"].get("peak_vram_gb")]
                cells += [f"{rs[0]['config']['lr']:g}", f"{rs[0]['config']['params']['allocated_trainable']:,}",
                          fmt(float(np.median(ep)), 1) if ep else "–",
                          fmt(float(np.median(vr)), 2) if vr else "–"]
            else:
                cells += ["–"] * 4
            L.append("| " + " | ".join(cells) + " |")

        L.append(f"\n### Gepaarte Seed-Differenzen ({prim}, Test)\n")
        L.append("| Vergleich | Rolle | n | Differenz | 95-%-KI | 90-%-KI | Einordnung |")
        L.append("|---|---|---:|---:|---|---|---|")
        for a, b, role, kind in SP.COMPARISONS:
            va, vb = values(runs, ds, a, prim), values(runs, ds, b, prim)
            seeds = sorted(set(va) & set(vb))
            n, mu, lo, hi = paired_ci([va[s] for s in seeds], [vb[s] for s in seeds], SP.CI)
            _, _, lo9, hi9 = paired_ci([va[s] for s in seeds], [vb[s] for s in seeds],
                                       SP.EQUIVALENCE["ci"])
            v = verdict(kind, lo, hi, lo9, hi9) if n >= 2 else "–"
            label = f"**{kind}**" if kind != "deskriptiv" else "deskriptiv"
            L.append(f"| `{a}` − `{b}` | {label}: {role} | {n} | {fmt(mu)} | [{fmt(lo)}, {fmt(hi)}] "
                     f"| [{fmt(lo9)}, {fmt(hi9)}] | {v} |")

        L.append(f"\n### Nebenmetriken für H1, H1b, H2 (Test, gepaarte Differenz, 95-%-KI)\n")
        L.append("| Vergleich | " + " | ".join(dspec["secondary"]) + " |")
        L.append("|---|" + "---|" * len(dspec["secondary"]))
        for a, b, role, kind in SP.COMPARISONS:
            if kind == "deskriptiv":
                continue
            cells = []
            for m in dspec["secondary"]:
                va, vb = values(runs, ds, a, m), values(runs, ds, b, m)
                seeds = sorted(set(va) & set(vb))
                n, mu, lo, hi = paired_ci([va[s] for s in seeds], [vb[s] for s in seeds], SP.CI)
                cells.append(f"{fmt(mu)} [{fmt(lo)}, {fmt(hi)}]" if n >= 2 else "–")
            L.append(f"| `{a}` − `{b}` ({kind}) | " + " | ".join(cells) + " |")

        subj = sorted({k for r in runs.values() if r["config"]["dataset"] == ds
                       for k in (r.get("test_per_subject") or {})}, key=int)
        if subj:
            L.append(f"\n### Je Testperson ({prim}, Mittel über Seeds, deskriptiv)\n")
            L.append("| Modell | " + " | ".join(f"Person {s}" for s in subj) + " |")
            L.append("|---|" + "---:|" * len(subj))
            for mk in SP.MODELS:
                cells = []
                for s in subj:
                    xs = [runs[(ds, mk, sd)]["test_per_subject"][s][prim] for sd in SP.SEEDS
                          if (ds, mk, sd) in runs and s in (runs[(ds, mk, sd)].get("test_per_subject") or {})]
                    cells.append(fmt(float(np.mean(xs))) if xs else "–")
                L.append(f"| `{mk}` | " + " | ".join(cells) + " |")

        L.append("\n### Laufzeit (Median der Trainingszeit je Epoche, RTX 3080)\n")
        base = [runs[(ds, "cnn1d", s)]["training"].get("epoch_s_median") for s in SP.SEEDS
                if (ds, "cnn1d", s) in runs]
        base = float(np.median(base)) if base else None
        L.append("| Modell | s/Epoche | × CNN1D | Linear-MACs | CUDA Graph |")
        L.append("|---|---:|---:|---:|---|")
        for mk in SP.MODELS:
            rs = [runs[(ds, mk, s)] for s in SP.SEEDS if (ds, mk, s) in runs]
            if not rs:
                continue
            e = float(np.median([r["training"]["epoch_s_median"] for r in rs]))
            L.append(f"| `{mk}` | {fmt(e, 2)} | {fmt(e / base, 1) if base else '–'} "
                     f"| {rs[0]['config']['macs']['total'] / 1e6:.1f} M | {'ja' if rs[0]['config']['cuda_graph'] else 'nein'} |")

        L.append("\n### C — gelernte Frequenzen von `dho` (deskriptiv, Mittel über Seeds)\n")
        bands = dict(SP.EEG_BANDS_HZ)
        L.append("| Modell | Median f [Hz] (Init) | " + " | ".join(
            f"{b} {lo:g}–{hi:g} Hz" for b, (lo, hi) in bands.items()) + " | > 15 Hz | ζ < " +
            f"{SP.RESONANT_ZETA:g} | Median ζ |")
        L.append("|---|---:|" + "---:|" * (len(bands) + 3))
        for mk in ("dho_last", "dho_power"):
            rs = [runs[(ds, mk, s)] for s in SP.SEEDS if (ds, mk, s) in runs and "intrinsics_best" in runs[(ds, mk, s)]]
            if not rs:
                continue
            f = [np.array(r["intrinsics_best"]["omega_hz"]) for r in rs]
            z = [np.array(r["intrinsics_best"]["zeta"]) for r in rs]
            cfg = rs[0]["config"]["model_cfg"]
            fs = rs[0]["intrinsics_best"]["fs"]
            init = np.logspace(math.log10(cfg["omega_min"]), math.log10(cfg["omega_max"]),
                               cfg["num_nodes"]) * fs / (2 * math.pi * cfg["patch_len"])
            fr = [np.mean([((x >= lo) & (x < hi)).mean() for x in f]) for lo, hi in bands.values()]
            L.append(f"| `{mk}` | {fmt(float(np.mean([np.median(x) for x in f])), 2)} "
                     f"({fmt(float(np.median(init)), 2)}) | "
                     + " | ".join(f"{100 * v:.0f} %" for v in fr)
                     + f" | {100 * np.mean([(x >= 15).mean() for x in f]):.0f} %"
                     + f" | {100 * np.mean([(x < SP.RESONANT_ZETA).mean() for x in z]):.0f} %"
                     + f" | {fmt(float(np.mean([np.median(x) for x in z])), 3)} |")
        L.append("")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-missing", action="store_true")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    runs = load_runs()
    bad = problems(runs)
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
