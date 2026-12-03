"""Fig. 2 of the BVM 2027 manuscript: paired ladder effects for three host architectures.

Data: figures/final/figE1_leiter_architekturen_daten.csv (frozen; written by
analysis/final_figures_ext.py). Same numbers as figE1, re-set for the 117 mm text width.
Output: ../0000-fig-ladder.pdf

    python paper/bvm2027/figsrc/fig_ladder.py [--steps 3|2] [preview.png]

Encoding: one row per dataset, one marker per architecture (shape AND colour carry the
architecture), 95 % t-interval as a line, filled marker = interval excludes zero, arrow =
interval extends beyond the shared x-range. Palette validated with the dataviz validator
(light surface: all checks pass; aqua below 3:1 contrast -> shapes + legend carry identity).
"""
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
    "font.size": 6.5, "axes.linewidth": 0.5,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2.0, "ytick.major.size": 0.0,
})

HERE = Path(__file__).resolve()
REPO = HERE.parents[3]
DATA = REPO / "figures/final/figE1_leiter_architekturen_daten.csv"
OUT = HERE.parents[1] / "0000-fig-ladder.pdf"
MM = 1 / 25.4

DS = ["bloodmnist", "pathmnist", "organamnist", "dermamnist", "octmnist", "retinamnist",
      "tissuemnist", "organsmnist"]
NAME = dict(zip(DS, ["Blood", "Path", "OrganA", "Derma", "OCT", "Retina", "Tissue", "OrganS"]))
ARCHS = [("pt", "Patch-HORN (PT)", "#2a78d6", "o"),
         ("bn", "Bottleneck (BN)", "#eb6834", "s"),
         ("ms", "MultiStage (MS)", "#1baf7a", "^")]
STEPS = [("dho-inertia", "DHO − Inertia\n(restoring force)"),
         ("inertia-leaky", "Inertia − Leaky\n(second state)"),
         ("leaky-residual", "Leaky − Residual\n(leak)")]
XLIM = (-3.0, 3.0)
INK, GREY, GRID = "#222222", "#666666", "#dddddd"


def main(n_steps: int, preview: str | None) -> None:
    rows = {}
    with open(DATA, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows[(r["arch"], r["step"], r["dataset"])] = (float(r["mean_P"]), float(r["ci_lo"]),
                                                          float(r["ci_hi"]))
    steps = STEPS[:n_steps]
    width, height = 117, 48 if n_steps == 3 else 46
    fig, axes = plt.subplots(1, n_steps, figsize=(width * MM, height * MM), sharey=True)
    # Reserve the top and bottom margins in millimetres, not as fractions: the legend, the
    # two-line panel titles and the axis label need a fixed amount of room, so fractional
    # margins make them overlap as soon as the figure is made shorter.
    fig.subplots_adjust(left=0.105, right=0.99, bottom=14.0 / height, top=1 - 6.5 / height,
                        wspace=0.08)
    offset = {"pt": -0.24, "bn": 0.0, "ms": 0.24}
    for ax, (step, title) in zip(axes, steps):
        ax.axvline(0, color=INK, lw=0.6, zorder=1)
        for x in (-2, -1, 1, 2):
            ax.axvline(x, color=GRID, lw=0.4, zorder=0)
        for i, ds in enumerate(DS):
            for arch, _, col, mk in ARCHS:
                m, lo, hi = rows[(arch, step, ds)]
                y = i + offset[arch]
                a, b = max(lo, XLIM[0]), min(hi, XLIM[1])
                ax.plot([a, b], [y, y], color=col, lw=0.9, solid_capstyle="butt", zorder=2)
                if lo < XLIM[0]:
                    ax.plot(XLIM[0] + 0.06, y, marker="<", ms=2.8, color=col, zorder=3, clip_on=False)
                if hi > XLIM[1]:
                    ax.plot(XLIM[1] - 0.06, y, marker=">", ms=2.8, color=col, zorder=3, clip_on=False)
                filled = lo > 0 or hi < 0
                if XLIM[0] <= m <= XLIM[1]:
                    ax.plot(m, y, marker=mk, ms=3.6 if mk != "^" else 4.0, mew=0.8, color=col,
                            mfc=col if filled else "white", zorder=4, clip_on=False)
                else:                       # mean outside the shared range: print it instead
                    xe = XLIM[1] if m > XLIM[1] else XLIM[0]
                    # On the marker's own row: an offset of a third of a row made the label
                    # read as belonging to the row above (a reviewer misattributed both).
                    ax.text(xe - 0.25 if m > 0 else xe + 0.25, y, f"{m:+.1f}",
                            ha="right" if m > 0 else "left", va="center", fontsize=5.5, color=INK)
        ax.set_xlim(*XLIM)
        ax.set_ylim(len(DS) - 0.5, -0.5)
        ax.set_xticks([-2, -1, 0, 1, 2])
        ax.set_xticklabels(["−2", "−1", "0", "+1", "+2"])
        ax.set_title(title, fontsize=6.5, color=INK, pad=3, linespacing=1.15)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(GREY)
        ax.tick_params(colors=GREY, labelcolor=INK)
    axes[0].set_yticks(range(len(DS)))
    axes[0].set_yticklabels([NAME[d] for d in DS])
    fig.text(0.55, 6.2 / height, "Δ macro-AUROC (percentage points), paired over 5 seeds, 95 % CI",
             ha="center", va="bottom", color=INK)
    handles = [plt.Line2D([], [], color=c, marker=mk, ms=3.8, mfc=c, lw=0.9, label=lab)
               for _, lab, c, mk in ARCHS]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.55, 0.4 / height), handlelength=1.6, columnspacing=1.6)
    fig.savefig(OUT)
    if preview:
        fig.savefig(preview, dpi=300)
    print(f"-> {OUT}")


if __name__ == "__main__":
    args = sys.argv[1:]
    n = 3
    if "--steps" in args:
        n = int(args[args.index("--steps") + 1])
        del args[args.index("--steps"):args.index("--steps") + 2]
    main(n, args[0] if args else None)
