"""Tabelle der Zeitreihen-Laeufe einer Phase (nur Validierung, wie gespeichert).

    python analysis/seq_report.py pilot
    python analysis/seq_report.py lr --epochs 1 5 10 30
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import RESULTS  # noqa: E402

ORDER = {"dho": 0, "inertia": 1, "leaky": 2, "residual": 3, "cnn1d": 4}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase")
    ap.add_argument("--epochs", nargs="+", type=int, default=[1, 3, 5, 10])
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    rows = [json.loads(f.read_text(encoding="utf-8"))
            for f in sorted((RESULTS / "seq" / a.phase).glob("*.json"))]
    rows.sort(key=lambda r: (r["config"]["dataset"], ORDER.get(r["config"]["model"], 9),
                             r["config"]["model_cfg"].get("readout", ""), r["config"]["lr"]))
    for ds in sorted({r["config"]["dataset"] for r in rows}):
        sub = [r for r in rows if r["config"]["dataset"] == ds]
        prim = sub[0]["config"]["primary"]
        print(f"\n### {ds} (Val-{prim})\n")
        head = ["Modell", "Readout", "LR", "Params", *[f"Ep. {e}" for e in a.epochs],
                "bestes (Ep.)", "s/Epoche", "Status"]
        print("| " + " | ".join(head) + " |")
        print("|" + "|".join(["---"] * 3 + ["---:"] * (len(head) - 4) + ["---"]) + "|")
        for r in sub:
            c, h = r["config"], r["history"]
            at = [f"{h[e - 1]['val'][prim]:.3f}" if len(h) >= e else "–" for e in a.epochs]
            best = r["best"]
            b = f"{best['val'][prim]:.3f} ({best['epoch']})" if best["val"] else "–"
            sec = sum(x["epoch_s"] for x in h) / max(len(h), 1)
            print(f"| {c['model']} | {c['model_cfg'].get('readout', '–') if c['model'] != 'cnn1d' else '–'} "
                  f"| {c['lr']:g} | {c['params']['allocated_trainable']:,} | " + " | ".join(at)
                  + f" | {b} | {sec:.1f} | {r['status']} |")


if __name__ == "__main__":
    main()
