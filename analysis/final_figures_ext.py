"""Abbildungen der Erweiterung (Variante B) -> figures/final/figE*.

    python analysis/final_figures_ext.py                      # nur aus der vollstaendigen Matrix
    python analysis/final_figures_ext.py --allow-incomplete   # Entwurf, *_ENTWURF

E1 ``figE1_leiter_architekturen``  Leitereffekte je Datensatz, drei Architekturen nebeneinander
E2 ``figE2_ueber_datensaetze``     Mittel ueber die acht Datensaetze je Architektur (Dosis-Wirkung)
E3 ``figE3_zustand``               Zustandswachstum und Participation Ratio, dho gegen inertia

Architekturfarben: validierte Kategoriepalette Slot 1-3, zusaetzlich Markerform; gefuellt =
Intervall schliesst 0 aus.  Zu jeder Abbildung eine CSV mit den gezeigten Werten.
"""
from __future__ import annotations

import json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import final_figures as FF  # noqa: E402  (Stil, Farben, save)
import final_protocol as FP  # noqa: E402
import final_report_ext as FRX  # noqa: E402

ARCH_COLOR = dict(pt="#2a78d6", bn="#eb6834", ms="#1baf7a")
ARCH_MARK = dict(pt="o", bn="s", ms="^")
STEPS = (("dho", "inertia"), ("inertia", "leaky"), ("leaky", "residual"))


def _interval(ax, x_lo, x_hi, y, m, col, mk, sig, lim):
    lo, hi = max(x_lo, -lim), min(x_hi, lim)
    ax.plot([lo, hi], [y, y], color=col, lw=1.1, zorder=2, solid_capstyle="round")
    for edge, clipped in ((-lim, x_lo < -lim), (lim, x_hi > lim)):
        if clipped:
            ax.plot(edge, y, "<" if edge < 0 else ">", ms=3.5, color=col, zorder=3)
    ax.plot(np.clip(m, -lim, lim), y, mk, ms=4, color=col, mfc=col if sig else "white", mec=col, mew=0.9, zorder=4)


def figE1(L_, draft):
    fig, axes = plt.subplots(1, 3, figsize=(FF.W, 3.6), sharey=True, gridspec_kw=dict(wspace=0.1))
    rows, dss = [], FP.ALL_DATASETS
    for ax, (a, b) in zip(axes, STEPS):
        FF.grid(ax, "x")
        ax.axvline(0, color=FF.INK2, lw=0.7, zorder=1)
        ends = [abs(v) for pre in FRX.ARCH for ds in dss
                for r in [L_.get((pre, a, b, ds, "macro_auroc"))] if r for v in (r["lo"], r["hi"])]
        lim = 1.25 * float(np.percentile(ends, 80)) if ends else 1.0
        for i, ds in enumerate(dss):
            for j, pre in enumerate(FRX.ARCH):
                r = L_.get((pre, a, b, ds, "macro_auroc"))
                if not r:
                    continue
                y = i + (j - 1) * 0.25
                _interval(ax, r["lo"], r["hi"], y, r["mean"], ARCH_COLOR[pre], ARCH_MARK[pre],
                          r["lo"] * r["hi"] > 0, lim)
                rows.append([pre, f"{a}-{b}", ds, r["n"], r["mean"], r["lo"], r["hi"]])
        ax.set_xlim(-lim, lim)
        ax.set_title(f"{a} − {b}", loc="left")
        ax.set_xlabel("Δ Macro-AUROC (P)")
    axes[0].set_yticks(range(len(dss)))
    axes[0].set_yticklabels([FRX.DS_LABEL[d] for d in dss])
    axes[0].invert_yaxis()
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker=ARCH_MARK[p], ls="", color=ARCH_COLOR[p], ms=4, label=FRX.ARCH[p]) for p in FRX.ARCH]
    fig.legend(handles=h, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.55, 1.03))
    fig.text(0.5, -0.03, "gepaarte Seed-Differenzen (n = 5), 95-%-KI; gefüllt: schließt 0 aus; "
             "Pfeil: Intervall über den Achsenrand hinaus", ha="center", fontsize=5.8, color=FF.INK2)
    FF.save(fig, "figE1_leiter_architekturen", rows, ["arch", "step", "dataset", "n", "mean_P", "ci_lo", "ci_hi"], draft)


def figE2(L_, draft):
    fig, axes = plt.subplots(1, 2, figsize=(FF.W, 2.2), gridspec_kw=dict(wspace=0.3))
    rows = []
    steps = STEPS + (("dho", "leaky"),)
    for ax, m, xl in zip(axes, ("macro_auroc", "accuracy"), ("Δ Macro-AUROC (P)", "Δ Accuracy (P)")):
        FF.grid(ax, "x")
        ax.axvline(0, color=FF.INK2, lw=0.7, zorder=1)
        for i, (a, b) in enumerate(steps):
            for j, pre in enumerate(FRX.ARCH):
                effs = [L_.get((pre, a, b, ds, m)) for ds in FP.ALL_DATASETS]
                r = FRX.across(effs)
                if not r:
                    continue
                y = i + (j - 1) * 0.25
                ax.plot([r["lo"], r["hi"]], [y, y], color=ARCH_COLOR[pre], lw=1.2, zorder=2)
                sig = r["lo"] * r["hi"] > 0
                ax.plot(r["mean"], y, ARCH_MARK[pre], ms=4.2, color=ARCH_COLOR[pre],
                        mfc=ARCH_COLOR[pre] if sig else "white", mec=ARCH_COLOR[pre], mew=0.9, zorder=3,
                        label=FRX.ARCH[pre] if i == 0 else None)
                rows.append([pre, f"{a}-{b}", m, r["n"], r["mean"], r["lo"], r["hi"]])
        ax.set_yticks(range(len(steps)))
        ax.set_yticklabels([f"{a} − {b}" for a, b in steps])
        ax.invert_yaxis()
        ax.set_xlabel(xl)
    axes[1].set_yticklabels([])
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.55, 1.08))
    fig.text(0.5, -0.14, "Mittel der acht Datensatzeffekte, 95-%-KI über die Datensätze (n = 8, deskriptiv)",
             ha="center", fontsize=5.8, color=FF.INK2)
    FF.save(fig, "figE2_ueber_datensaetze", rows, ["arch", "step", "metric", "n_datasets", "mean_P", "ci_lo", "ci_hi"], draft)


def figE3(draft):
    sn = sorted((FRX.D["statenorm"] / "ext").glob("statenorm_*.json"))
    if not sn:
        print("  (figE3: Zustandsnorm fehlt noch)"); return
    s = json.loads(sn[-1].read_text(encoding="utf-8"))["summary"]
    fig, axes = plt.subplots(1, 2, figsize=(FF.W, 2.3), gridspec_kw=dict(wspace=0.35))
    rows = []
    for ax, m, yl in zip(axes, ("growth", "pr_cov"), ("Zustandswachstum rms_T / rms_1", "Participation Ratio")):
        FF.grid(ax)
        for j, pre in enumerate(FRX.ARCH):
            for c_i, c in enumerate(("dho", "inertia", "leaky")):
                vals = [s[f"{ds}/{pre}_{c}/{m}"]["mean"] for ds in FP.ALL_DATASETS if f"{ds}/{pre}_{c}/{m}" in s]
                if not vals:
                    continue
                x = j * 4 + c_i
                ax.scatter(np.full(len(vals), x) + np.linspace(-0.2, 0.2, len(vals)), vals, s=6,
                           color=ARCH_COLOR[pre], alpha=0.55, lw=0, zorder=2)
                ax.plot([x - 0.35, x + 0.35], [np.median(vals)] * 2, color=FF.INK, lw=1.2, zorder=3)
                rows += [[pre, c, m, ds, s[f"{ds}/{pre}_{c}/{m}"]["mean"]] for ds in FP.ALL_DATASETS
                         if f"{ds}/{pre}_{c}/{m}" in s]
        ax.set_xticks([j * 4 + c for j in range(3) for c in range(3)])
        ax.set_xticklabels([c for _ in range(3) for c in ("dho", "inert.", "leaky")], rotation=45, ha="right",
                           fontsize=5.8)
        for j, pre in enumerate(FRX.ARCH):
            ax.text(j * 4 + 1, 1.02, FRX.ARCH[pre], transform=ax.get_xaxis_transform(), ha="center",
                    fontsize=6, color=ARCH_COLOR[pre])
        if m == "growth":
            ax.set_yscale("log")
        ax.set_ylabel(yl)
    fig.text(0.5, -0.12, "Punkte: Mittel über 5 Seeds je Datensatz; Strich: Median über die Datensätze",
             ha="center", fontsize=5.8, color=FF.INK2)
    FF.save(fig, "figE3_zustand", rows, ["arch", "cell", "metric", "dataset", "mean"], draft)


def main(allow_incomplete=False):
    runs, missing, problems = FRX.load()
    miss_a = [m for m in missing if FP.ALL_MODELS[m[0]]["priority"] == "A"]
    if (miss_a or problems) and not allow_incomplete:
        print(f"ABBRUCH: {len(miss_a)} A-Laeufe fehlen, {len(problems)} Probleme")
        return 1
    draft = bool(missing or problems)
    L_ = {}
    for pre in FRX.ARCH:
        for a, b, _ in FP.LADDER:
            for ds in FP.ALL_DATASETS:
                for m in ("macro_auroc", "accuracy"):
                    L_[(pre, a, b, ds, m)] = FRX.paired(runs, f"{pre}_{a}", f"{pre}_{b}", ds, m)
    figE1(L_, draft); figE2(L_, draft); figE3(draft)
    return 0


if __name__ == "__main__":
    raise SystemExit(main("--allow-incomplete" in sys.argv))
