"""Gepaarte Seed-Differenzen mit 95%-Konfidenzintervall (Paper-Plan, Abschnitt 6).

Vergleicht Modelle paarweise ueber *dieselben* Seeds -- das ist deutlich
trennschaerfer als der Vergleich zweier Mittelwerte mit unabhaengigen Streuungen.

Aufruf:  python analysis/stats.py
"""
import glob, json, os, re
from collections import defaultdict

import numpy as np

T975 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365,
        9: 2.306, 10: 2.262}


def collect(pattern, keyfn):
    g = defaultdict(dict)
    for f in glob.glob(pattern):
        k = keyfn(os.path.basename(f)[:-5])
        if k is None:
            continue
        key, seed = k
        g[key][seed] = json.load(open(f, encoding="utf-8"))
    return g


def paired(g, a, b, metric="test_acc"):
    seeds = sorted(set(g.get(a, {})) & set(g.get(b, {})))
    if len(seeds) < 2:
        return None
    d = np.array([g[a][s][metric] - g[b][s][metric] for s in seeds])
    se = d.std(ddof=1) / np.sqrt(len(d))
    t = T975.get(len(d), 2.0)
    return len(d), d.mean(), d.mean() - t * se, d.mean() + t * se


def show(g, pairs, title, metrics=("test_acc", "test_auroc")):
    print(f"\n{title}")
    for a, b in pairs:
        for m in metrics:
            r = paired(g, a, b, m)
            if r is None:
                continue
            n, mu, lo, hi = r
            sig = "signifikant" if lo * hi > 0 else "n.s."
            an = a[1] if isinstance(a, tuple) else a
            bn = b[1] if isinstance(b, tuple) else b
            print(f"  {an:9} - {bn:9} {m:11} n={n}  {mu:+.4f}  [{lo:+.4f}, {hi:+.4f}]  {sig}")


if __name__ == "__main__":
    print("=== Gepaarte Seed-Differenzen, 95%-KI ===")
    g = collect("results/ladder_*.json",
                lambda b: (lambda m: (m.group(1), int(m.group(2))))(re.match(r"ladder_(\w+?)_s(\d+)", b)))
    g.update(collect("results/base_*.json",
                     lambda b: (lambda m: ("tinycnn", int(m.group(1))))(re.match(r"base_tinycnn_s(\d+)", b))))
    show(g, [("dho", "leaky"), ("leaky", "residual"), ("dho", "residual"), ("dho", "tinycnn")],
         "CIFAR-10")

    gm = collect("results/med_*.json",
                 lambda b: (lambda m: ((m.group(1), m.group(2)), int(m.group(3))))(
                     re.match(r"med_(\w+?)_(\w+?)_s(\d+)", b)))
    for ds in ("bloodmnist", "organamnist", "pathmnist"):
        show(gm, [((ds, "dho"), (ds, "leaky")), ((ds, "dho"), (ds, "residual")),
                  ((ds, "dho"), (ds, "tinycnn"))], ds)

    gr = collect("results/readout_*.json",
                 lambda b: (lambda m: ((m.group(1), m.group(2)), int(m.group(3))))(
                     re.match(r"readout_(.+)_sp(\d+)_s(\d+)", b)))
    for sp in ("1", "4"):
        show(gr, [(("resonance", sp), ("last_mean", sp)),
                  (("resonance", sp), ("last", sp)),
                  (("last_mean", sp), ("last", sp))], f"Readouts bei steps_per_patch={sp}")
