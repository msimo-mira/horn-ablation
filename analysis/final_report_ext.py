"""Auswertung der Erweiterung (Variante B) -> FINAL_ERGEBNISSE_ERWEITERUNG.md + JSON/CSV.

    python analysis/final_report_ext.py                    # bricht ab, wenn A-Laeufe fehlen
    python analysis/final_report_ext.py --allow-incomplete # vorlaeufig, klar markiert

Setzt ``FINAL_PROTOKOLL_ERWEITERUNG.md`` §7 um, wie am 29.09. vor den Laeufen festgelegt:

* Leiter (``dho-inertia``, ``inertia-leaky``, ``leaky-residual``, ``dho-leaky``) je
  Architektur (Patch-HORN ``pt``, Bottleneck ``bn``, MultiStage ``ms``) und Datensatz:
  gepaarte Seed-Differenzen, 95-%-t-Intervall.  MultiStage auf den drei v1-Datensaetzen
  kommt aus v1 (gleiches Modell, gleiche LR, gleiches Training).
* H1: ``pt: dho - inertia`` je Datensatz, Anzahl Datensaetze mit Intervall > 0 / < 0.
* H2: Differenz der Leitereffekte zwischen Architekturen je Datensatz (Welch, die Seeds
  sind ueber Architekturen unabhaengig) und Mittel der acht Datensatzeffekte je
  Architektur mit t-Intervall ueber die Datensaetze (deskriptiv).
* H3: Zustandswachstum und Participation Ratio aus ``statenorm/ext``.
* Deskriptiv: die sechs v1-Vergleiche auf den fuenf neuen Datensaetzen, absolute Werte
  aller Modelle, Benchmark aller 16 Modelle (ein Job).
"""
from __future__ import annotations

import csv, json, math, sys
from pathlib import Path

import numpy as np
from scipy import stats as sps

sys.path.insert(0, str(Path(__file__).resolve().parent))
import final_protocol as FP  # noqa: E402
import final_report as FR  # noqa: E402
import final_train as FT  # noqa: E402
from paths import RESULTS, ROOT  # noqa: E402

D = FP.result_dirs(RESULTS)
OUT = D["base"] / "report_ext"
MD = ROOT / "FINAL_ERGEBNISSE_ERWEITERUNG.md" if Path(RESULTS).resolve() == (ROOT / "results").resolve() \
    else OUT / "FINAL_ERGEBNISSE_ERWEITERUNG.md"
ARCH = {"pt": "Patch-HORN", "bn": "Bottleneck", "ms": "MultiStage"}
DS_LABEL = dict(FR.DS_LABEL, dermamnist="DermaMNIST", octmnist="OCTMNIST", retinamnist="RetinaMNIST",
                tissuemnist="TissueMNIST", organsmnist="OrganSMNIST")
CELLS = ("dho", "inertia", "leaky", "residual")


def expected():
    """Alle Laeufe, die die Erweiterungsauswertung braucht (inkl. v1-MultiStage/Baselines)."""
    out = []
    for key in FP.ALL_MODELS:
        for ds in FP.ALL_DATASETS:
            if key == "resnet18" or key in FP.EXT_MODELS or key in FP.MODELS:
                for s in FP.SEEDS:
                    out.append((key, ds, s))
    return out


def load():
    runs, missing, problems, md5 = {}, [], [], {}
    for key, ds, s in expected():
        st, r = FT.result_state(D["main"] / f"{FP.final_tag(key, ds, s)}.json")
        if st != "complete":
            missing.append((key, ds, s, st)); continue
        runs[(key, ds, s)] = r
        want = FP.protocol_for(key, ds)[1]
        tag = r["tag"]
        if r["kind"] != "final":
            problems.append(f"{tag}: kind={r['kind']}")
        if r["protocol_sha256"] != want:
            problems.append(f"{tag}: Protokoll {r['protocol_sha256'][:10]} statt {want[:10]}")
        if r["environment"]["git"].get("dirty"):
            problems.append(f"{tag}: Arbeitsbaum war nicht sauber")
        if r["dataset"].get("file_md5_matches_medmnist_info") is False:
            problems.append(f"{tag}: MedMNIST-Datei weicht von medmnist.INFO ab")
        if r["training"]["diverged"]:
            problems.append(f"{tag}: divergiert")
        md5.setdefault(ds, set()).add(json.dumps(r["dataset"]["split_md5"], sort_keys=True))
    for ds, v in md5.items():
        if len(v) > 1:
            problems.append(f"{ds}: {len(v)} verschiedene Split-Pruefsummen")
    return runs, missing, problems


def paired(runs, a, b, ds, metric="macro_auroc"):
    return FR.paired(runs, a, b, ds, metric)


def welch(ra, rb):
    """Differenz zweier gepaarter Effekte aus unabhaengigen Seed-Saetzen (Welch)."""
    if not ra or not rb:
        return None
    da, db = np.array(ra["per_seed"]), np.array(rb["per_seed"])
    va, vb = da.var(ddof=1) / len(da), db.var(ddof=1) / len(db)
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(da) - 1) + vb ** 2 / (len(db) - 1)) if va + vb > 0 else 1
    t = sps.t.ppf(0.975, df)
    m = da.mean() - db.mean()
    return dict(mean=float(m), lo=float(m - t * se), hi=float(m + t * se), df=float(df))


def across(effects):
    """Mittel der Datensatzeffekte mit t-Intervall ueber die Datensaetze (deskriptiv)."""
    v = np.array([e["mean"] for e in effects if e])
    if len(v) < 2:
        return None
    h = sps.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / math.sqrt(len(v))
    return dict(mean=float(v.mean()), lo=float(v.mean() - h), hi=float(v.mean() + h), n=len(v))


def ci(r, nd=2):
    return FR.ci(r, nd)


def main(allow_incomplete=False):
    runs, missing, problems = load()
    miss_a = [m for m in missing if FP.ALL_MODELS[m[0]]["priority"] == "A"]
    if (miss_a or problems) and not allow_incomplete:
        print(f"ABBRUCH: {len(miss_a)} A-Laeufe fehlen, {len(problems)} Probleme")
        for p in problems[:30]:
            print("  ", p)
        for m in miss_a[:20]:
            print("   fehlt", m)
        return 1
    prelim = bool(missing or problems)
    metrics = FP.METRICS

    # --------------------------------------------------------------- Leiter je Architektur
    L_ = {}
    for pre in ARCH:
        for a, b, _ in FP.LADDER:
            for ds in FP.ALL_DATASETS:
                for m in metrics:
                    L_[(pre, a, b, ds, m)] = paired(runs, f"{pre}_{a}", f"{pre}_{b}", ds, m)

    L = [f"# Erweiterung (Variante B) — Ergebnisse{' (VORLÄUFIG)' if prelim else ''}", "",
         f"> Erzeugt von `analysis/final_report_ext.py` am {FT.utc_now()}. Protokoll `{FP.EXT_VERSION}` "
         f"(SHA-256 `{FP.ext_protocol_sha256()[:16]}…`, vorab festgelegt in "
         "[`FINAL_PROTOKOLL_ERWEITERUNG.md`](FINAL_PROTOKOLL_ERWEITERUNG.md)); MultiStage auf Blood/Path/"
         f"OrganA aus v1 (`{FP.V1_SHA256[:8]}…`). {len(runs)} von {len(expected())} Läufen vollständig.", ""]
    if prelim:
        L += [f"> **Vorläufig:** {len(missing)} Läufe fehlen, {len(problems)} Prüfungen nicht bestanden.", ""]
    L += ["**Prüfungen:** " + ("alle bestanden — Protokoll-Hash je Lauf wie erwartet, identische Split-"
                               "Prüfsummen je Datensatz, sauberer Git-Stand, MedMNIST-MD5 geprüft, keine "
                               "Divergenz." if not problems else "; ".join(problems[:10])), "",
          "Konventionen wie in `FINAL_ERGEBNISSE.md`: Test-Macro-AUROC in Prozentpunkten, gepaarte Differenzen "
          "über 5 Seeds mit 95-%-t-Intervall, **fett = Intervall schließt 0 aus**, deskriptiv.", ""]

    # --------------------------------------------------------------- LR
    L += ["## Eingefrorene Learning Rates der neuen Architekturen", "",
          "| Modell | LR | am Gitterrand | Validierungs-Macro-AUROC je LR |", "|---|---:|---|---|"]
    for k in FP.EXT_MODELS:
        f = D["frozen"] / f"{k}.json"
        if f.exists():
            fz = json.loads(f.read_text(encoding="utf-8"))
            L.append(f"| {FP.ALL_MODELS[k]['label']} | {fz['lr']:g} | {'**ja**' if fz['at_grid_edge'] else 'nein'} | "
                     + "  ".join(f"{g['lr']:g}: {g['val_macro_auroc']:.5f}" for g in fz["grid"]) + " |")
    L.append("")

    # --------------------------------------------------------------- H1
    h1 = {ds: L_[("pt", "dho", "inertia", ds, "macro_auroc")] for ds in FP.ALL_DATASETS}
    pos = sum(1 for r in h1.values() if r and r["lo"] > 0)
    neg = sum(1 for r in h1.values() if r and r["hi"] < 0)
    L += ["## H1 — Rückstellkraft in Patch-HORN (`dho − inertia`)", "",
          f"Intervall > 0 auf **{pos} von {len(FP.ALL_DATASETS)}** Datensätzen, < 0 auf {neg}.", ""]

    # --------------------------------------------------------------- Leiter-Tabelle (H1/H2)
    L += ["## Leiter je Architektur (Macro-AUROC)", "",
          "| Datensatz | Schritt | Patch-HORN | Bottleneck | MultiStage | Patch − MultiStage (Welch) |",
          "|---|---|---|---|---|---|"]
    did = {}
    for ds in FP.ALL_DATASETS:
        for a, b, what in FP.LADDER:
            r = {pre: L_[(pre, a, b, ds, "macro_auroc")] for pre in ARCH}
            w = welch(r["pt"], r["ms"])
            did[(a, b, ds, "pt-ms")] = w
            did[(a, b, ds, "pt-bn")] = welch(r["pt"], r["bn"])
            did[(a, b, ds, "bn-ms")] = welch(r["bn"], r["ms"])
            L.append(f"| {DS_LABEL[ds]} | `{a} − {b}` | {ci(r['pt'])} | {ci(r['bn'])} | {ci(r['ms'])} | {ci(w)} |")
    L.append("")

    # --------------------------------------------------------------- H2 zusammengefasst
    L += ["## H2 — Architekturabhängigkeit, über die acht Datensätze", "",
          "Mittel der acht Datensatzeffekte je Architektur, t-Intervall über die Datensätze (n = 8, deskriptiv); "
          "dazu die Zahl der Datensätze, auf denen das Intervall die Null ausschließt.", "",
          "| Schritt | Metrik | Patch-HORN | Bottleneck | MultiStage | Datensätze > 0 (pt / bn / ms) |",
          "|---|---|---|---|---|---|"]
    h2 = {}
    for a, b, what in FP.LADDER:
        for m in ("macro_auroc", "accuracy"):
            cells_ = []
            cnt = []
            for pre in ARCH:
                effs = [L_[(pre, a, b, ds, m)] for ds in FP.ALL_DATASETS]
                h2[(pre, a, b, m)] = across(effs)
                cells_.append(ci(h2[(pre, a, b, m)]))
                cnt.append(str(sum(1 for e in effs if e and e["lo"] > 0)))
            L.append(f"| `{a} − {b}` ({what}) | {m} | " + " | ".join(cells_) + f" | {' / '.join(cnt)} |")
    L.append("")

    # --------------------------------------------------------------- Accuracy-Leiter
    L += ["## Leiter je Architektur (Accuracy)", "",
          "| Datensatz | `dho − inertia` Patch | Bottleneck | MultiStage | `dho − leaky` Patch | Bottleneck | MultiStage |",
          "|---|---|---|---|---|---|---|"]
    for ds in FP.ALL_DATASETS:
        row = [ci(L_[(pre, "dho", "inertia", ds, "accuracy")]) for pre in ARCH] + \
              [ci(L_[(pre, "dho", "leaky", ds, "accuracy")]) for pre in ARCH]
        L.append(f"| {DS_LABEL[ds]} | " + " | ".join(row) + " |")
    L.append("")

    # --------------------------------------------------------------- H3
    sn = sorted((D["statenorm"] / "ext").glob("statenorm_*.json"))
    if sn:
        s = json.loads(sn[-1].read_text(encoding="utf-8"))["summary"]
        L += ["## H3 — Zustandswachstum und Participation Ratio", "",
              "`growth` = rms am letzten / ersten Schritt; `pr_cov` = Participation Ratio der Kanalkovarianz "
              "des Endzustands (Definitionen: `FINAL_PROTOKOLL.md` §10).", "",
              "| Datensatz | Größe | Architektur | dho | inertia | leaky | dho − inertia |", "|---|---|---|---|---|---|---|"]
        for ds in FP.ALL_DATASETS:
            for m in ("growth", "pr_cov"):
                for pre in ARCH:
                    g = lambda c: s.get(f"{ds}/{pre}_{c}/{m}")
                    cell = lambda c: f"{g(c)['mean']:.2f} ± {g(c)['sd']:.2f}" if g(c) and g(c).get("sd") is not None else "—"
                    d = s.get(f"{ds}/{pre}_dho-{pre}_inertia/{m}")
                    L.append(f"| {DS_LABEL[ds]} | {m} | {ARCH[pre]} | {cell('dho')} | {cell('inertia')} | "
                             f"{cell('leaky')} | {ci(d) if d else '—'} |")
        L.append("")
    else:
        L += ["## H3", "", "Zustandsnorm/PR noch nicht vorhanden.", ""]

    # --------------------------------------------------------------- neue Datensaetze: v1-Vergleiche
    P6 = {(a, b, ds, m): paired(runs, a, b, ds, m) for a, b, _ in FP.COMPARISONS
          for ds in FP.EXT_DATASETS for m in metrics}
    L += ["## Die sechs v1-Vergleiche auf den neuen Datensätzen", "",
          "| Vergleich | Datensatz | Δ Macro-AUROC | Δ Accuracy | Δ Macro-F1 | Δ Balanced Acc. |", "|---|---|---|---|---|---|"]
    for a, b, what in FP.COMPARISONS:
        for ds in FP.EXT_DATASETS:
            L.append(f"| {FP.MODELS[a]['label']} − {FP.MODELS[b]['label']} | {DS_LABEL[ds]} | "
                     + " | ".join(ci(P6[(a, b, ds, m)]) for m in ("macro_auroc", "accuracy", "macro_f1",
                                                                   "balanced_accuracy")) + " |")
    L.append("")

    # --------------------------------------------------------------- absolute Werte
    L += ["## Absolute Werte (Mittel ± SD, 5 Seeds)", ""]
    for ds in FP.ALL_DATASETS:
        L += [f"### {DS_LABEL[ds]}", "", "| Modell | Parameter | Macro-AUROC | Accuracy | Macro-F1 | Trainingszeit |",
              "|---|---:|---|---|---|---:|"]
        for k in FP.ALL_MODELS:
            a = FR.agg(runs, k, ds)
            if not a:
                continue
            f = lambda m: f"{a[m]['mean'] * 100:.2f} ± {a[m]['sd'] * 100:.2f}"
            L.append(f"| {FP.ALL_MODELS[k]['label']} | {a['params']:,} | {f('macro_auroc')} | {f('accuracy')} | "
                     f"{f('macro_f1')} | {a['train_time_s']['mean']:.0f} s |".replace(",", "."))
        L.append("")

    # --------------------------------------------------------------- Benchmark
    B = FR.bench(FP.ext_protocol_sha256())
    if B:
        L += ["## Laufzeit (Benchmark aller 16 Modelle in einem Job, PathMNIST-Form)", "",
              "| Modell | Inferenz fp32 bs1 | Inferenz fp32 bs64 je Bild | Training bs64 je Schritt | Peak-Speicher Training |",
              "|---|---:|---:|---:|---:|"]
        for k in FP.ALL_MODELS:
            g = lambda mode, bs: B.get((k, FP.DEV_DATASET, mode, bs))
            i1, i64, t64 = g("inference_fp32", 1), g("inference_fp32", 64), g("train_bf16", 64)
            if i64:
                L.append(f"| {FP.ALL_MODELS[k]['label']} | {i1['median_ms']:.2f} ms{FR._flag(i1)} | "
                         f"{i64['ms_per_sample']:.3f} ms{FR._flag(i64)} | {t64['median_ms']:.1f} ms{FR._flag(t64)} | "
                         f"{t64['peak_mem_bytes'] / 2 ** 20:.0f} MiB |")
        L += ["", "† wie in `FINAL_ERGEBNISSE.md`: Rundenmediane > 30 % auseinander, nicht interpretieren.", ""]

    if missing:
        L += ["## Fehlende Läufe", "", ", ".join(f"`{FP.final_tag(k, ds, s)}`" for k, ds, s, _ in missing[:200]), ""]

    OUT.mkdir(parents=True, exist_ok=True)
    MD.write_text("\n".join(L), encoding="utf-8")
    FT.atomic_write_json(OUT / "final_report_ext.json", dict(
        created_utc=FT.utc_now(), preliminary=prelim, ext_protocol_sha256=FP.ext_protocol_sha256(),
        n_runs=len(runs), missing=missing, problems=problems,
        ladder={"/".join(k): v for k, v in L_.items() if v},
        diff_in_diff={"/".join(k): v for k, v in did.items() if v},
        across_datasets={"/".join(k): v for k, v in h2.items() if v},
        h1=dict(pos=pos, neg=neg, n=len(FP.ALL_DATASETS)),
        v1_comparisons_new={"/".join(k): v for k, v in P6.items() if v}))
    with open(OUT / "ladder_ext.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["arch", "step", "dataset", "metric", "n", "mean_P", "ci_lo", "ci_hi"])
        for (pre, a, b, ds, m), v in L_.items():
            if v:
                w.writerow([pre, f"{a}-{b}", ds, m, v["n"], v["mean"], v["lo"], v["hi"]])
    print(f"{'VORLAEUFIG: ' if prelim else ''}{len(runs)} Laeufe -> {MD.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(allow_incomplete="--allow-incomplete" in sys.argv))
