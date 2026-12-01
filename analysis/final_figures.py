"""Paper-Abbildungen aus der eingefrorenen finalen Matrix -> figures/final/.

    python analysis/final_figures.py            # verweigert, wenn A-Laeufe fehlen
    python analysis/final_figures.py --allow-incomplete   # Entwurf, Dateiname *_ENTWURF

1. ``fig1_leiter``    Architektur und mechanistische Leiter (residual -> leaky -> inertia ->
                      dho), Test-Macro-AUROC je Seed gepaart, Mittel mit 95-%-KI.
2. ``fig2_paarweise`` Gepaarte Differenzen DHO minus Kontrolle, sechs Vergleiche x drei
                      Datensaetze, 95-%-KI (Macro-AUROC und Accuracy getrennt, keine
                      Doppelachse).
3. ``fig3_effizienz`` Macro-AUROC gegen Parameter, Conv/Linear-MACs und reale Trainingszeit
                      (alle Laeufe auf RTX 3080), log-Achsen, ResNet-18 als Kontext markiert.

Zu jeder Abbildung liegt eine CSV mit genau den gezeigten Werten daneben (Tabellenansicht).
Farben: validierte Kategoriepalette (Slot 1-3, paarweise CVD-sicher), Identitaet
zusaetzlich ueber Markerform bzw. direkte Beschriftung.
"""
from __future__ import annotations

import csv, math, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import final_protocol as FP  # noqa: E402
import final_report as FR  # noqa: E402
from paths import FIGURES  # noqa: E402
from stats import T975  # noqa: E402

OUT = FIGURES / "final"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
DS_COLOR = dict(bloodmnist="#2a78d6", pathmnist="#eb6834", organamnist="#1baf7a")
DS_MARK = dict(bloodmnist="o", pathmnist="s", organamnist="^")
FAM_COLOR = dict(horn="#2a78d6", conv="#eb6834", context=MUTED)
SHORT = dict(ms_dho="dho", ms_inertia="inertia", ms_leaky="leaky", ms_residual="residual",
             tinycnn12="CNN-12", tinycnn14="CNN-14", resnet20w4="ResNet-20", resnet18="ResNet-18")
W = 4.8  # Zoll, ~12,2 cm Textbreite

plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.5,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})


def family(k):
    return "horn" if k.startswith("ms_") else ("context" if k == "resnet18" else "conv")


def grid(ax, axis="y"):
    ax.grid(True, axis=axis, color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)


def mean_ci(v):
    v = np.asarray(v, float)
    if len(v) < 2:
        return float(v.mean()), float("nan")
    return float(v.mean()), float(T975[len(v)] * v.std(ddof=1) / math.sqrt(len(v)))


def save(fig, name, rows, header, draft):
    OUT.mkdir(parents=True, exist_ok=True)
    stem = name + ("_ENTWURF" if draft else "")
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{stem}.{ext}", dpi=300, bbox_inches="tight")
    with open(OUT / f"{stem}_daten.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)
    plt.close(fig)
    print(f"  -> figures/final/{stem}.pdf")


def fig1(runs, draft):
    ladder = ["ms_residual", "ms_leaky", "ms_inertia", "ms_dho"]
    fig = plt.figure(figsize=(W, 3.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[0.75, 1.6], hspace=0.42, wspace=0.28)
    ax0 = fig.add_subplot(gs[0, :]); ax0.axis("off")
    ax0.set_title("a  Architektur: dieselbe MultiStage-Architektur, nur die Zelle wechselt", loc="left")
    boxes = [("Bild\n28×28", False), ("Conv–BN–ReLU\n12 Kanäle", False),
             ("Oszillator × 8\nK: dw 3×3 + 1×1\nGN, SiLU", True),
             ("Pool · Conv 24\nPool · Conv 48", False), ("GAP →\nLinear", False)]
    widths = [0.12, 0.17, 0.27, 0.17, 0.12]
    gap = (1 - sum(widths)) / (len(widths) - 1)
    x = 0.0
    for (t, hl), w in zip(boxes, widths):
        ax0.add_patch(plt.Rectangle((x, 0.52), w, 0.40, transform=ax0.transAxes,
                                    fc="#e8f1fc" if hl else "white",
                                    ec=FAM_COLOR["horn"] if hl else MUTED, lw=0.8 if hl else 0.6))
        ax0.text(x + w / 2, 0.72, t, ha="center", va="center", fontsize=5.6, transform=ax0.transAxes,
                 linespacing=1.1)
        if x + w < 0.99:
            ax0.annotate("", xy=(x + w + gap, 0.72), xytext=(x + w, 0.72), xycoords="axes fraction",
                         arrowprops=dict(arrowstyle="-|>", lw=0.6, color=INK2, mutation_scale=6))
        x += w + gap
    eq = [("residual", r"$x \leftarrow x + \alpha\,\tanh(u + gK(x))$"),
          ("leaky", r"$x \leftarrow (1-2\gamma)\,x + \alpha\,\tanh(u + gK(x))$"),
          ("inertia", r"$y \leftarrow e^{-2\gamma}y + \alpha\,\tanh(u + gK(y)),\;\; x \leftarrow x + y$"),
          ("dho", r"$y \leftarrow e^{-2\gamma}y + \alpha\,\tanh(u + gK(y)) - \omega^2 x,\;\; x \leftarrow x + y$")]
    for j, (name, e) in enumerate(eq):
        col, row = j // 2, j % 2
        ax0.text(0.0 + col * 0.50, 0.30 - row * 0.2, name, fontsize=6, transform=ax0.transAxes,
                 color=FAM_COLOR["horn"] if name == "dho" else INK2, weight="bold" if name == "dho" else None)
        ax0.text(0.10 + col * 0.50, 0.30 - row * 0.2, e, fontsize=6, transform=ax0.transAxes, color=INK2)
    rows = []
    axes = [fig.add_subplot(gs[1, c]) for c in range(3)]
    for c, (ax, ds) in enumerate(zip(axes, FP.DATASETS)):
        grid(ax)
        for s in FP.SEEDS:
            v = [runs[(k, ds, s)]["test"]["macro_auroc"] * 100 if (k, ds, s) in runs else np.nan for k in ladder]
            ax.plot(range(4), v, color="#d8d7d2", lw=0.7, zorder=1)
        for i, k in enumerate(ladder):
            vals = [runs[(k, ds, s)]["test"]["macro_auroc"] * 100 for s in FP.SEEDS if (k, ds, s) in runs]
            if not vals:
                continue
            m, h = mean_ci(vals)
            ax.errorbar(i, m, yerr=h, fmt="o", ms=4, color=FAM_COLOR["horn"], ecolor=FAM_COLOR["horn"],
                        elinewidth=1.0, capsize=0, zorder=3, mec="white", mew=0.6)
            rows.append([ds, k, len(vals), m, h] + vals)
        ax.set_xticks(range(4)); ax.set_xticklabels([SHORT[k] for k in ladder], rotation=35, ha="right")
        ax.set_xlim(-0.4, 3.4)
        ax.set_title(("b  " if c == 0 else "") + FR.DS_LABEL[ds], loc="left")
        if c == 0:
            ax.set_ylabel("Test-Macro-AUROC (%)")
    fig.text(0.5, -0.04, "graue Linien: einzelne Seeds (gepaart); Punkte: Mittel mit 95-%-KI", ha="center",
             fontsize=5.8, color=INK2)
    save(fig, "fig1_leiter", rows, ["dataset", "model", "n", "mean_pct", "ci95_half"] +
         [f"seed{s}" for s in FP.SEEDS], draft)


def fig2(P, draft):
    """2 x 3: Metrik x Datensatz, jede Achse mit eigener Skala -- sonst verschwinden die
    kleinen, aber engen Effekte auf Blood/OrganA hinter den breiten PathMNIST-Intervallen."""
    comps = FP.COMPARISONS
    metrics = (("macro_auroc", "Δ Macro-AUROC (P)"), ("accuracy", "Δ Accuracy (P)"))
    fig, axes = plt.subplots(2, 3, figsize=(W, 3.7), sharey=True, gridspec_kw=dict(wspace=0.12, hspace=0.5))
    rows = []
    for r_i, (m, xl) in enumerate(metrics):
        for c_i, ds in enumerate(FP.DATASETS):
            ax = axes[r_i, c_i]
            grid(ax, "x")
            ax.axvline(0, color=INK2, lw=0.7, zorder=1)
            col = DS_COLOR[ds]
            for i, (a, b, _) in enumerate(comps):
                r = P.get((a, b, ds, m))
                if not r:
                    continue
                sig = r["lo"] * r["hi"] > 0
                ax.plot([r["lo"], r["hi"]], [i, i], color=col, lw=1.2, zorder=2, solid_capstyle="round")
                ax.plot(r["mean"], i, DS_MARK[ds], ms=4.2, zorder=3, mew=1.0,
                        color=col, mfc=col if sig else "white", mec=col)
                rows.append([f"{a}-{b}", ds, m, r["n"], r["mean"], r["lo"], r["hi"], sig])
            if r_i == 0:
                ax.set_title(FR.DS_LABEL[ds], loc="left")
            ax.set_xlabel(xl)
            lo, hi = ax.get_xlim()
            span = max(abs(lo), abs(hi))
            ax.set_xlim(-span, span)
    axes[0, 0].set_yticks(range(len(comps)))
    axes[0, 0].set_yticklabels([f"{SHORT[a]} − {SHORT[b]}" for a, b, _ in comps])
    axes[0, 0].invert_yaxis()
    fig.text(0.5, -0.02, "gepaarte Seed-Differenzen (n = 5), 95-%-KI; gefüllt: Intervall schließt 0 aus; "
             "Achsen je Panel verschieden skaliert", ha="center", fontsize=5.8, color=INK2)
    save(fig, "fig2_paarweise", rows, ["comparison", "dataset", "metric", "n", "mean_P", "ci_lo", "ci_hi",
                                       "ci_excludes_0"], draft)


def fig3(runs, draft):
    xs = [("params", "Parameter", lambda r: r["model_info"]["params"]["allocated_trainable"]),
          ("macs", "Conv/Linear-MACs je Bild", lambda r: r["model_info"]["analytic_conv_linear_macs"]["total"]),
          ("time", "Trainingszeit je Lauf (s)", lambda r: r["training"]["train_time_s"])]
    fig, axes = plt.subplots(len(FP.DATASETS), 3, figsize=(W, 5.0), sharex="col", sharey="row",
                             gridspec_kw=dict(hspace=0.22, wspace=0.12))
    rows = []
    for c_i, (xk, xl, f) in enumerate(xs):
        allx = [f(r) for r in runs.values()]
        lo, hi = (min(allx) / 2.2, max(allx) * 2.2) if allx else (1, 10)
        for r_i, ds in enumerate(FP.DATASETS):
            ax = axes[r_i, c_i]
            grid(ax, "both")
            pts = []
            for k in FP.MODELS:
                rs = [runs[(k, ds, s)] for s in FP.SEEDS if (k, ds, s) in runs]
                if not rs:
                    continue
                x = float(np.mean([f(r) for r in rs]))
                m, h = mean_ci([r["test"]["macro_auroc"] * 100 for r in rs])
                fam = family(k)
                ax.errorbar(x, m, yerr=h, fmt={"horn": "o", "conv": "s", "context": "D"}[fam], ms=3.6,
                            color=FAM_COLOR[fam], elinewidth=0.9, capsize=0, mec="white", mew=0.5, zorder=3)
                pts.append((k, x, m))
                rows.append([ds, k, xk, x, m, h, len(rs)])
            # Beschriftung nur, wo sie nicht kollidiert: in der obersten Zeile alle, sonst die Anker
            for k, x, m in pts:
                show = k == "ms_dho" or (family(k) != "horn" and (r_i == 0 or k in ("tinycnn12", "resnet18")))
                if show:
                    left = k == "resnet18" or (k == "ms_dho" and c_i < 2)
                    dy = {"tinycnn12": -4, "tinycnn14": 4}.get(k, 0)
                    ax.annotate(SHORT[k], (x, m), xytext=(-3 if left else 3, dy), textcoords="offset points",
                                fontsize=4.8, color=INK2, ha="right" if left else "left", va="center")
            ax.set_xscale("log")
            ax.set_xlim(lo, hi)
            if r_i == len(FP.DATASETS) - 1:
                ax.set_xlabel(xl)
            if c_i == 0:
                ax.set_ylabel(f"{FR.DS_LABEL[ds]}\nMacro-AUROC (%)")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker=mk, ls="", color=FAM_COLOR[fa], ms=4, label=lb)
               for fa, mk, lb in (("horn", "o", "HORN MultiStage (4 Zellen)"),
                                  ("conv", "s", "TinyCNN / ResNet-20"),
                                  ("context", "D", "ResNet-18 (Kontext)"))]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.95))
    fig.text(0.5, 0.015, "Mittel über 5 Seeds mit 95-%-KI; alle Läufe auf RTX 3080; log-Achsen",
             ha="center", fontsize=5.8, color=INK2)
    save(fig, "fig3_effizienz", rows, ["dataset", "model", "x", "x_value", "auroc_mean_pct", "ci95_half", "n"], draft)


def main(allow_incomplete=False):
    runs, missing, problems, *_ = FR.load()
    miss_a = [m for m in missing if FP.MODELS[m[0]]["priority"] == "A"]
    if (miss_a or problems) and not allow_incomplete:
        print(f"ABBRUCH: {len(miss_a)} A-Laeufe fehlen, {len(problems)} Probleme -- Abbildungen nur aus "
              "der vollstaendigen Matrix (oder --allow-incomplete fuer Entwuerfe)")
        return 1
    draft = bool(missing or problems)
    P = {(a, b, ds, m): FR.paired(runs, a, b, ds, m) for a, b, _ in FP.COMPARISONS
         for ds in FP.DATASETS for m in ("macro_auroc", "accuracy")}
    fig1(runs, draft); fig2(P, draft); fig3(runs, draft)
    return 0


if __name__ == "__main__":
    raise SystemExit(main("--allow-incomplete" in sys.argv))
