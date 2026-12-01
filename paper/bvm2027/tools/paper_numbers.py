"""Every number used in the manuscript, computed from the frozen result files.

    python paper/bvm2027/tools/paper_numbers.py        # writes paper/bvm2027/ZAHLEN.md

Sources (read-only; PAPER_PLAN.md names the same ones):
  results/final/main/final_*.json                  640 final runs (absolute values, train time)
  results/final/report/final_report.json           v1 paired comparisons, synthetic task
  results/final/report_ext/final_report_ext.json   ladder per architecture, Welch, v1 comparisons
                                                   on the new datasets, means across datasets
  results/final/bench/bench_*_1825808.json         benchmark of all 16 models in one job
  figures/final/figE3_zustand_daten.csv            state growth and participation ratio
  results/final/posthoc/omega.csv                  learned frequencies (post hoc)
  results/final/synth/main/*.json                  synthetic frequency control, per seed
  results/seq/final/seqfinal_*.json                90 runs of the pre-specified EEG/ECG
                                                   follow-up (protocol seq-1)
  results/power/main/power_*.json                  80 runs of the exploratory energy readout
                                                   (protocol power-1), paired with the ext-1
                                                   runs final_pt_{dho,inertia}_*.json above

The manuscript takes its numbers only from ZAHLEN.md; ZAHLEN.md is regenerated, never edited.
"""
import csv
import glob
import json
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1] / "ZAHLEN.md"
DS = ["bloodmnist", "pathmnist", "organamnist", "dermamnist", "octmnist", "retinamnist",
      "tissuemnist", "organsmnist"]
NAME = dict(zip(DS, ["Blood", "Path", "OrganA", "Derma", "OCT", "Retina", "Tissue", "OrganS"]))
ARCH = {"pt": "Patch-HORN", "bn": "Bottleneck", "ms": "MultiStage"}
PROTOCOLS = {"6a3b5e94", "fd4ce055"}
SEEDS = (1, 2, 3, 4, 5)

# Follow-up on physiological signals (SEQ_PROTOKOLL.md, seq-1) and the exploratory energy
# readout (POWER_PROTOKOLL.md, power-1).  The hashes pin the protocol the runs belong to.
SEQ_SHA = "5754c7c60071a10793899c331c76ce1d376f5987cd6a3c71d2deda3944396770"
POWER_SHA = "81fffb7d7456a40f3713857872480e2dc5c877d76c3beb95accac377755b76a5"
SEQ_DS = {"sleepedf20": ("Sleep-EDF-20", "macro_f1", ("accuracy", "kappa", "macro_auroc")),
          "ptbxl_super": ("PTB-XL", "macro_auroc", ("bce",))}
SEQ_MODELS = ["dho_power", "dho_last", "leaky_power", "leaky_last", "inertia_power",
              "inertia_last", "residual_power", "residual_last", "cnn1d"]
# Pre-specified comparisons (SEQ_PROTOKOLL.md); H2 additionally uses a 90 % interval against
# the equivalence margin of +-2 points.
SEQ_COMPARISONS = [("dho_power", "inertia_power", "H1"), ("dho_last", "inertia_last", "H1b"),
                   ("dho_power", "leaky_power", "descriptive"),
                   ("dho_last", "leaky_last", "descriptive"),
                   ("dho_power", "cnn1d", "H2")]
SEQ_MARGIN = 2.0                      # percentage points, pre-specified
EEG_DELTA_HZ = (0.5, 4.0)
RESONANT_ZETA = 0.05


def load(path):
    return json.load(open(REPO / path, encoding="utf-8"))


def iv(d, scale=1.0):
    """'+m [lo, hi]' with a star when the interval excludes zero."""
    m, lo, hi = scale * d["mean"], scale * d["lo"], scale * d["hi"]
    return f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]" + ("*" if lo > 0 or hi < 0 else "")


def excl(d):
    return 1 if d["lo"] > 0 else (-1 if d["hi"] < 0 else 0)


def t_ci(d, conf=0.95):
    """Mean of d with a t-interval: (n, mean, lo, hi).  Same rule as the analysis scripts."""
    from scipy.stats import t
    d = list(d)
    n = len(d)
    if n < 2:
        return n, (d[0] if n else math.nan), math.nan, math.nan
    m = st.mean(d)
    h = float(t.ppf(0.5 + conf / 2, n - 1)) * st.stdev(d) / math.sqrt(n)
    return n, m, m - h, m + h


def civ(d, conf=0.95):
    """'+m [lo, hi]' for a list of paired differences; * when the interval excludes zero."""
    n, m, lo, hi = t_ci(d, conf)
    return f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]" + ("*" if lo > 0 or hi < 0 else "")



# ================================================= follow-up on physiological signals (seq-1)
def seq_runs():
    """{(dataset, model_key, seed): run} for the complete runs of protocol seq-1."""
    runs = {}
    for f in sorted(glob.glob(str(REPO / "results/seq/final/seqfinal_*.json"))):
        r = json.load(open(f, encoding="utf-8"))
        if r.get("status") != "complete" or r.get("protocol_sha256") != SEQ_SHA:
            continue
        runs[(r["config"]["dataset"], r["model_key"], r["config"]["seed"])] = r
    return runs


def seq_section():
    runs = seq_runs()
    out = ["## Folgeexperiment EEG/EKG (`seq-1`, vorab festgelegt)", "",
           f"Einzelläufe gelesen: {len(runs)} (erwartet 90). Primärmetrik Sleep-EDF-20 Macro-F1, "
           "PTB-XL Macro-AUROC, beides in %; Differenzen gepaart über die Seeds 1–5.", ""]

    def v(ds, mk, metric):
        # kappa and the primary rates are reported in percent; a loss such as bce is not.
        sc = 1.0 if metric in ("bce", "nll") else 100.0
        return [sc * runs[(ds, mk, s)]["test"][metric] for s in SEEDS if (ds, mk, s) in runs]

    for ds, (name, prim, secondary) in SEQ_DS.items():
        out += [f"### {name} (`{ds}`), Test", "",
                f"| Modell | n | {prim} (Mittel ± SD) | Params | Linear-MACs | s/Epoche | LR |",
                "|---|---:|---:|---:|---:|---:|---:|"]
        for mk in SEQ_MODELS:
            xs = v(ds, mk, prim)
            rs = [runs[(ds, mk, s)] for s in SEEDS if (ds, mk, s) in runs]
            if not rs:
                continue
            ep = st.median(r["training"]["epoch_s_median"] for r in rs)
            c = rs[0]["config"]
            out.append(f"| `{mk}` | {len(xs)} | {st.mean(xs):.2f} ± {st.stdev(xs):.2f} | "
                       f"{c['params']['allocated_trainable']:,} | {c['macs']['total'] / 1e6:.1f} M | "
                       f"{ep:.2f} | {c['lr']:g} |")
        out.append("")
        base = st.median(runs[(ds, "cnn1d", s)]["training"]["epoch_s_median"]
                         for s in SEEDS if (ds, "cnn1d", s) in runs)
        for mk in ["dho_power", "dho_last"]:
            e = st.median(runs[(ds, mk, s)]["training"]["epoch_s_median"]
                          for s in SEEDS if (ds, mk, s) in runs)
            out.append(f"* Trainingszeit je Epoche `{mk}` / `cnn1d`: {e:.2f} s / {base:.2f} s "
                       f"= {e / base:.0f}×")
        out += ["", "| Vergleich | Rolle | Differenz [95-%-KI] | 90-%-KI | Einordnung |",
                "|---|---|---|---|---|"]
        for a, b, kind in SEQ_COMPARISONS:
            d = [x - y for x, y in zip(v(ds, a, prim), v(ds, b, prim))]
            _, _, lo9, hi9 = t_ci(d, 0.90)
            _, _, lo, hi = t_ci(d)
            if kind == "H2":
                note = (f"im Rand ±{SEQ_MARGIN:g} P" if -SEQ_MARGIN <= lo9 and hi9 <= SEQ_MARGIN
                        else f"nicht äquivalent (±{SEQ_MARGIN:g} P)")
            else:
                note = "Intervall > 0" if lo > 0 else ("Intervall < 0" if hi < 0 else "n.s.")
            out.append(f"| `{a}` − `{b}` | {kind} | {civ(d)} | [{lo9:+.2f}, {hi9:+.2f}] | {note} |")
        out.append("")
        sec = ", ".join(f"{m} {st.mean(v(ds, 'dho_power', m)):.3f} / {st.mean(v(ds, 'cnn1d', m)):.3f}"
                        for m in secondary)
        out += [f"* Nebenmetriken `dho_power` / `cnn1d` (% außer bce): {sec}", ""]
        for mk in ["dho_power", "dho_last"]:
            rs = [runs[(ds, mk, s)] for s in SEEDS if (ds, mk, s) in runs]
            z = [x for r in rs for x in r["intrinsics_best"]["zeta"]]
            fz = [x for r in rs for x in r["intrinsics_best"]["omega_hz"]]
            lo, hi = EEG_DELTA_HZ
            # Pooled over all nodes and seeds.  SEQ_ERGEBNISSE.md averages the per-seed median
            # over seeds instead (PTB-XL: 0.082 there, 0.083 here) -- same data, other aggregation.
            out.append(f"* `{mk}` (alle Knoten und Seeds zusammengefasst): Median ζ "
                       f"{st.median(z):.3f}; {100 * sum(x < RESONANT_ZETA for x in z) / len(z):.0f} % "
                       f"der Knoten ζ < {RESONANT_ZETA:g}; "
                       f"{100 * sum(lo <= x < hi for x in fz) / len(fz):.0f} % "
                       f"im Band {lo:g}–{hi:g} Hz")
        c = runs[(ds, "dho_power", SEEDS[0])]["config"]
        out += [f"* Daten: Train/Val/Test {c['sizes']['train']:,} / {c['sizes']['val']:,} / "
                f"{c['sizes']['test']:,}; {c['epochs']} Epochen, Batch {c['batch_size']}", ""]
    return out


# ============================================ exploratory energy readout on MedMNIST (power-1)
def power_section(runs):
    """power-1 runs against the ext-1 `last` runs already loaded in `runs`, paired over seeds."""
    last = defaultdict(dict)
    for (mk, ds), rs in runs.items():
        if mk in ("pt_dho", "pt_inertia"):
            for r in rs:
                last[(mk, ds)][r["config"]["seed"]] = 100 * r["test"]["macro_auroc"]
    power = defaultdict(dict)
    n_power = 0
    for f in sorted(glob.glob(str(REPO / "results/power/main/power_*.json"))):
        r = json.load(open(f, encoding="utf-8"))
        if r.get("status") != "complete" or r.get("protocol_sha256") != POWER_SHA:
            continue
        n_power += 1
        power[(r["config"]["model_key"], r["config"]["dataset"])][r["config"]["seed"]] = \
            100 * r["test"]["macro_auroc"]

    def d(src_a, src_b, ds):
        va, vb = src_a[0][(src_a[1], ds)], src_b[0][(src_b[1], ds)]
        return [va[s] - vb[s] for s in sorted(set(va) & set(vb))]

    P, L = power, last
    comparisons = [
        ("DHO: Energie − Endzustand", lambda ds: d((P, "pt_dho_power"), (L, "pt_dho"), ds)),
        ("Inertia: Energie − Endzustand",
         lambda ds: d((P, "pt_inertia_power"), (L, "pt_inertia"), ds)),
        ("DHO − Inertia mit Energie-Readout",
         lambda ds: d((P, "pt_dho_power"), (P, "pt_inertia_power"), ds)),
        ("(DHO − Inertia)_Energie − (DHO − Inertia)_Endzustand",
         lambda ds: [x - y for x, y in zip(d((P, "pt_dho_power"), (P, "pt_inertia_power"), ds),
                                           d((L, "pt_dho"), (L, "pt_inertia"), ds))]),
    ]
    out = ["## Energie-Readout in Patch-HORN (`power-1`, **explorativ**, nachträglich beschlossen)", "",
           f"Einzelläufe gelesen: {n_power} (erwartet 80), gepaart mit den `ext-1`-Läufen "
           "`final_pt_dho` und `final_pt_inertia`. Test-Macro-AUROC in Prozentpunkten; je Datensatz "
           "gepaart über 5 Seeds, die Spalte „über Datensätze“ ist das t-Intervall über die acht "
           "Datensatzeffekte (n = 8).", "",
           "| Vergleich | " + " | ".join(NAME[x] for x in DS) + " | über Datensätze | > 0 | < 0 |",
           "|---|" + "---:|" * len(DS) + "---|---|---|"]
    for label, fn in comparisons:
        cis = [t_ci(fn(ds)) for ds in DS]
        cells = [f"{m:+.2f}" + ("*" if lo > 0 or hi < 0 else "") for _, m, lo, hi in cis]
        pos = [NAME[ds] for ds, (_, _, lo, hi) in zip(DS, cis) if lo > 0]
        neg = [NAME[ds] for ds, (_, _, lo, hi) in zip(DS, cis) if hi < 0]
        out.append(f"| {label} | " + " | ".join(cells) + " | " + civ([c[1] for c in cis]) +
                   f" | {len(pos)}/8 {pos} | {len(neg)}/8 {neg} |")
    out += ["", "Absolute Mittelwerte (Test-Macro-AUROC %, Mittel ± SD über 5 Seeds):", "",
            "| Datensatz | dho Energie | dho Endzustand | inertia Energie | inertia Endzustand |",
            "|---|---:|---:|---:|---:|"]
    for ds in DS:
        cells = []
        for t_, mk in [(P, "pt_dho_power"), (L, "pt_dho"), (P, "pt_inertia_power"), (L, "pt_inertia")]:
            xs = list(t_[(mk, ds)].values())
            cells.append(f"{st.mean(xs):.2f} ± {st.stdev(xs):.2f}")
        out.append(f"| {NAME[ds]} | " + " | ".join(cells) + " |")
    out.append("")
    return out



# ================================================ paired differences on the synthetic control
def synth_section():
    """Seed-paired differences of the synthetic frequency task (results/final/synth/main)."""
    runs = {}
    for f in sorted(glob.glob(str(REPO / "results/final/synth/main/*.json"))):
        r = json.load(open(f, encoding="utf-8"))
        if r.get("status") != "complete":
            continue
        runs.setdefault(r["config"]["model_key"], {})[r["config"]["seed"]] = \
            100 * r["test"]["accuracy"]
    out = ["## Synthetische Frequenzaufgabe \u2014 gepaarte Differenzen \u00fcber die Seeds 1\u20135", "",
           f"Einzell\u00e4ufe gelesen: {sum(len(v) for v in runs.values())}. Accuracy in Prozentpunkten; "
           "die Seeds bestimmen Initialisierung und Batch-Reihenfolge, die Daten sind f\u00fcr alle "
           "Modelle identisch (Seeds 0/2/1).", "",
           "| Vergleich | n | Differenz [95-%-KI] |", "|---|---:|---|"]
    for a, b in [("horn_dho", "horn_inertia"), ("horn_dho", "horn_leaky"),
                 ("horn_dho", "conv1d_w5"), ("horn_dho", "conv1d_w32")]:
        va, vb = runs.get(a, {}), runs.get(b, {})
        seeds = sorted(set(va) & set(vb))
        d = [va[x] - vb[x] for x in seeds]
        out.append(f"| `{a}` \u2212 `{b}` | {len(d)} | {civ(d)} |")
    out.append("")
    return out


def main():
    out = ["# Zahlenblatt für das Manuskript", "",
           "> Erzeugt von `paper/bvm2027/tools/paper_numbers.py` aus den eingefrorenen Ergebnisdateien. "
           "**Nicht von Hand ändern.** Test-Macro-AUROC in Prozent bzw. Prozentpunkten (P), sofern "
           "nicht anders angegeben; Intervalle 95 %, gepaart über 5 Seeds; * = Intervall schließt 0 aus.", ""]

    # ------------------------------------------------------------------ absolute values from runs
    runs = defaultdict(list)
    for f in glob.glob(str(REPO / "results/final/main/final_*.json")):
        r = json.load(open(f, encoding="utf-8"))
        if r.get("status") != "complete" or r.get("kind") != "final":
            continue
        if r.get("protocol_sha256", "")[:8] not in PROTOCOLS:
            continue
        c = r["config"]
        runs[(c["model_key"], c["dataset"])].append(r)
    n_runs = sum(len(v) for v in runs.values())
    out.append(f"Einzelläufe gelesen: {n_runs} (erwartet 640).")
    out.append("")

    def agg(model, ds, metric="macro_auroc"):
        rs = runs.get((model, ds), [])
        xs = [100 * r["test"][metric] for r in rs]
        return (st.mean(xs), st.stdev(xs), len(xs)) if len(xs) > 1 else (math.nan, math.nan, len(xs))

    def params(model, ds):
        rs = runs.get((model, ds), [])
        return rs[0]["model_info"]["params"]["allocated_trainable"] if rs else None

    def train(model, ds):
        rs = runs.get((model, ds), [])
        return st.mean(r["training"]["train_time_s"] for r in rs) if rs else math.nan

    rep = load("results/final/report/final_report.json")
    ext = load("results/final/report_ext/final_report_ext.json")

    def ms_vs(other, ds, metric="macro_auroc"):
        k1 = f"ms_dho-{other}/{ds}/{metric}"
        k2 = f"ms_dho/{other}/{ds}/{metric}"
        return rep["paired"].get(k1) or ext["v1_comparisons_new"].get(k2)

    models = ["ms_dho", "tinycnn12", "tinycnn14", "resnet20w4", "resnet18", "bn_dho", "pt_dho"]
    out += ["## Tab. 1 — Test-Macro-AUROC (%), Mittel ± SD über 5 Seeds", "",
            "| Datensatz | " + " | ".join(models) + " | MS-DHO − TinyCNN-12 |",
            "|---|" + "---:|" * len(models) + "---|"]
    for ds in DS:
        cells = []
        for m in models:
            mean, sd, n = agg(m, ds)
            cells.append(f"{mean:.2f} ± {sd:.2f}" + ("" if n == 5 else f" (n={n})"))
        d = ms_vs("tinycnn12", ds)
        out.append(f"| {NAME[ds]} | " + " | ".join(cells) + f" | {iv(d) if d else '—'} |")
    out.append("")
    out += ["Parameter (allokiert) je Datensatz:", "",
            "| Datensatz | " + " | ".join(models) + " |", "|---|" + "---:|" * len(models)]
    for ds in DS:
        out.append(f"| {NAME[ds]} | " + " | ".join(str(params(m, ds)) for m in models) + " |")
    out.append("")
    deltas = [ms_vs("tinycnn12", ds) for ds in DS]
    out.append(f"* MS-DHO − TinyCNN-12: {min(d['mean'] for d in deltas):+.2f} … "
               f"{max(d['mean'] for d in deltas):+.2f} P; Intervall > 0: "
               f"{[NAME[ds] for ds, d in zip(DS, deltas) if excl(d) > 0]}, < 0: "
               f"{[NAME[ds] for ds, d in zip(DS, deltas) if excl(d) < 0]}")
    for other in ["tinycnn14", "resnet20w4"]:
        ds_ = [ms_vs(other, ds) for ds in DS]
        out.append(f"* MS-DHO − {other}: {min(d['mean'] for d in ds_):+.2f} … "
                   f"{max(d['mean'] for d in ds_):+.2f} P; > 0: "
                   f"{[NAME[ds] for ds, d in zip(DS, ds_) if excl(d) > 0]}, < 0: "
                   f"{[NAME[ds] for ds, d in zip(DS, ds_) if excl(d) < 0]}")
    gap = [agg("ms_dho", ds)[0] - agg("pt_dho", ds)[0] for ds in DS]
    out.append(f"* MS-DHO − PT-DHO (absolut): {min(gap):.2f} … {max(gap):.2f} P")
    rn = [NAME[ds] for ds in DS if agg("resnet18", ds)[0] < agg("ms_dho", ds)[0]]
    out.append(f"* ResNet-18 unter MS-DHO auf: {rn}")
    out.append("")

    # ------------------------------------------------------------------ ladder
    L = ext["ladder"]
    out += ["## Leiter je Architektur (Macro-AUROC, gepaart) und Welch Patch − MultiStage", ""]
    for a, b in [("dho", "inertia"), ("inertia", "leaky"), ("leaky", "residual"), ("dho", "leaky")]:
        out += [f"### `{a} − {b}`", "", "| Datensatz | Patch-HORN | Bottleneck | MultiStage | PT − MS (Welch) |",
                "|---|---|---|---|---|"]
        for ds in DS:
            cells = [iv(L[f"{arch}/{a}/{b}/{ds}/macro_auroc"]) for arch in ["pt", "bn", "ms"]]
            w = ext["diff_in_diff"].get(f"{a}/{b}/{ds}/pt-ms")
            cells.append(iv(w) if w else "—")
            out.append(f"| {NAME[ds]} | " + " | ".join(cells) + " |")
        for arch in ["pt", "bn", "ms"]:
            ds_ = [L[f"{arch}/{a}/{b}/{ds}/macro_auroc"] for ds in DS]
            acr = ext["across_datasets"].get(f"{arch}/{a}/{b}/macro_auroc")
            out.append(f"* {ARCH[arch]}: Mittel {min(d['mean'] for d in ds_):+.2f} … "
                       f"{max(d['mean'] for d in ds_):+.2f}; > 0 auf "
                       f"{sum(excl(d) > 0 for d in ds_)}/8 {[NAME[x] for x, d in zip(DS, ds_) if excl(d) > 0]}; "
                       f"< 0 auf {sum(excl(d) < 0 for d in ds_)}/8 "
                       f"{[NAME[x] for x, d in zip(DS, ds_) if excl(d) < 0]}"
                       + (f"; über Datensätze {iv(acr)}" if acr else ""))
        w = [ext["diff_in_diff"].get(f"{a}/{b}/{ds}/pt-ms") for ds in DS]
        if all(w):
            out.append(f"* Welch PT − MS: > 0 auf {sum(excl(d) > 0 for d in w)}/8 "
                       f"{[NAME[x] for x, d in zip(DS, w) if excl(d) > 0]}, < 0 auf "
                       f"{[NAME[x] for x, d in zip(DS, w) if excl(d) < 0]}")
        out.append("")
    acc = ext["across_datasets"].get("pt/dho/inertia/accuracy")
    if acc:
        out += [f"* Patch-HORN `dho − inertia` Accuracy über Datensätze: {iv(acc)}", ""]

    # ------------------------------------------------------------------ cost
    out += ["## Kosten", ""]
    bench = load("results/final/bench/bench_NVIDIA_GeForce_RTX_3080_1825808.json")
    env = bench["environment"]
    gpu = next((v for k, v in env.items() if "gpu" in k.lower() or "device" in k.lower()), "?")
    out.append(f"* Benchmark-Job 1825808, GPU: {gpu}, torch {env.get('torch')}, "
               f"CUDA (torch) {env.get('cuda_torch_built_with')}")
    lat = defaultdict(dict)
    for r in bench["rows"]:
        if r["mode"] == "inference_fp32":
            lat[r["model_key"]][(r["dataset"], r["batch_size"])] = r["median_ms"]
    for m in ["ms_dho", "bn_dho", "pt_dho", "tinycnn12", "tinycnn14", "resnet20w4", "resnet18"]:
        vals = lat.get(m, {})
        s = ", ".join(f"{ds}/bs{bs}: {x:.3f} ms" for (ds, bs), x in sorted(vals.items()))
        out.append(f"* Inferenz fp32 {m}: {s}")
    for m in ["ms_dho", "bn_dho", "pt_dho"]:
        for key in lat.get(m, {}):
            if key in lat.get("tinycnn12", {}):
                out.append(f"* Latenzverhältnis {m} / tinycnn12 @ {key}: "
                           f"{lat[m][key] / lat['tinycnn12'][key]:.1f}×")
    tr = [(NAME[ds], train("ms_dho", ds) / train("tinycnn12", ds)) for ds in DS]
    out.append("* Trainingszeit je Lauf MS-DHO / TinyCNN-12: " + ", ".join(f"{n} {x:.1f}×" for n, x in tr))
    trp = [(NAME[ds], train("pt_dho", ds) / train("tinycnn12", ds)) for ds in DS]
    out.append("* Trainingszeit je Lauf PT-DHO / TinyCNN-12: " + ", ".join(f"{n} {x:.1f}×" for n, x in trp))
    cfg = {}
    for f in ["analysis/final/final_configs.json", "analysis/final/final_configs_ext.json"]:
        for row in load(f)["rows"]:
            cfg[(row["model_key"], row["dataset"])] = row
    for m in ["ms_dho", "bn_dho", "pt_dho", "tinycnn12"]:
        xs = sorted({cfg[(m, ds)]["analytic_conv_linear_macs"]["total"] for ds in DS if (m, ds) in cfg})
        out.append(f"* Conv/Linear-MACs {m}: " + ", ".join(f"{x / 1e6:.2f} M" for x in xs))
    for m in ["ms_dho", "bn_dho", "pt_dho"]:
        r = [cfg[(m, ds)]["analytic_conv_linear_macs"]["total"] / cfg[("tinycnn12", ds)]
             ["analytic_conv_linear_macs"]["total"] for ds in DS if (m, ds) in cfg]
        out.append(f"* MACs-Verhältnis {m} / tinycnn12: {min(r):.2f} … {max(r):.2f}×")
    for m in ["ms_inertia", "ms_residual", "bn_inertia", "bn_residual", "pt_inertia", "pt_residual"]:
        dead = sorted({cfg[(m, ds)]["params_grad_dead"] for ds in DS if (m, ds) in cfg})
        share = max(cfg[(m, ds)]["params_grad_dead"] / cfg[(m, ds)]["params_allocated"]
                    for ds in DS if (m, ds) in cfg)
        out.append(f"* ungenutzte Parameter {m}: {dead} (max. {100 * share:.2f} %)")
    out.append("")

    # ------------------------------------------------------------------ state and omega
    out += ["## Zustand (Wachstum rms_T/rms_1, Participation Ratio pr_cov; Mittelwerte)", ""]
    zs = defaultdict(dict)
    with open(REPO / "figures/final/figE3_zustand_daten.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            zs[(r["arch"], r["metric"], r["dataset"])][r["cell"]] = float(r["mean"])
    for a in ["pt", "bn", "ms"]:
        g = [zs[(a, "growth", ds)] for ds in DS]
        ratio = [v["inertia"] / v["dho"] for v in g]
        out.append(f"* {ARCH[a]}: Wachstum dho {min(v['dho'] for v in g):.1f} … {max(v['dho'] for v in g):.1f}, "
                   f"inertia {min(v['inertia'] for v in g):.1f} … {max(v['inertia'] for v in g):.1f}, "
                   f"leaky {min(v['leaky'] for v in g):.1f} … {max(v['leaky'] for v in g):.1f}; "
                   f"inertia/dho {min(ratio):.1f} … {max(ratio):.1f}×")
        p = [zs[(a, "pr_cov", ds)] for ds in DS]
        out.append(f"  PR dho < PR inertia (Mittel) auf {sum(v['dho'] < v['inertia'] for v in p)}/8")
    out.append("")
    out += ["## Gelernte Frequenzen (post hoc, `dho`)", "",
            "Definitionen: Zyklen je Unroll = ω·T/(2π) je Knoten. „Zyklen-Median“ = Median über Seeds des "
            "Knotenmedians. „Zyklen-Maximum“ = Maximum über **alle** Knoten und Seeds (so im Paper). "
            "`EXPERIMENTE_LOG.md` nennt als Maximum das **Mittel über Seeds** des Knotenmaximums "
            "(MS 0,39–0,44, BN ≤ 0,90, PT 3,6–6,6) — gleiche Daten, andere Aggregation.", "",
            "| Architektur | T | ω-Median je Datensatz (min … max) | Zyklen-Median | Zyklen-Maximum |",
            "|---|---:|---|---|---|"]
    om = defaultdict(list)
    with open(REPO / "results/final/posthoc/omega.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            om[(r["model_key"], r["dataset"])].append(r)
    for mk in ["ms_dho", "bn_dho", "pt_dho"]:
        w = {ds: st.median(float(x["omega_median"]) for x in om[(mk, ds)]) for ds in DS}
        c = {ds: st.median(float(x["cycles_median"]) for x in om[(mk, ds)]) for ds in DS}
        cm = {ds: max(float(x["cycles_max"]) for x in om[(mk, ds)]) for ds in DS}
        z = {ds: st.median(float(x["zeta_median"]) for x in om[(mk, ds)]) for ds in DS}
        mm = {ds: st.mean(float(x["cycles_max"]) for x in om[(mk, ds)]) for ds in DS}
        out.append(f"| {mk} | {om[(mk, DS[0])][0]['T']} | {min(w.values()):.3f} … {max(w.values()):.3f} | "
                   f"{min(c.values()):.2f} … {max(c.values()):.2f} | {min(cm.values()):.2f} … {max(cm.values()):.2f} "
                   f"(Mittel über Seeds: {min(mm.values()):.2f} … {max(mm.values()):.2f}) |")
        out.append(f"|  |  | je Datensatz: " + ", ".join(f"{NAME[d]} {w[d]:.3f}" for d in DS) +
                   " | " + ", ".join(f"{NAME[d]} {c[d]:.2f}" for d in DS) + " | ζ " +
                   ", ".join(f"{NAME[d]} {z[d]:.2f}" for d in DS) + " |")
    out.append("")

    # ------------------------------------------------------------------ synthetic task
    out += ["## Positivkontrolle (Accuracy %, 95-%-KI)", ""]
    for k, v in rep["synth"].items():
        out.append(f"* {k}: {v['acc']:.2f} [{v['acc'] - v['ci_half']:.2f}, {v['acc'] + v['ci_half']:.2f}], "
                   f"{v['params']} Parameter, LR {v['lr']}, Training {v['train_s']:.0f} s")
    out.append("")

    out += synth_section()
    out += seq_section()
    out += power_section(runs)

    OUT.write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print(f"-> {OUT}  ({n_runs} runs)")


if __name__ == "__main__":
    main()
