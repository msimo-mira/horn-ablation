"""Bereitet die Rohdaten der Zeitreihen-Experimente zu je einer npz auf.

Beide Ausgaben haben dasselbe Format (``data/seq/<name>.npz``):

    x       (n, C, L) float16, standardisiert
    split   (n,) int8     0 = train, 1 = val, 2 = test
    y_*     Labels je Aufgabe (einfach: (n,) int8; mehrfach: (n, K) uint8)
    meta    JSON-String: Abtastrate, Klassen, Split-Regel, Quellen, Normierung

**Sleep-EDF-20** (``sleepedf20.npz``): EEG Fpz-Cz, 100 Hz, 30-s-Epochen (L = 3000).
Stadien nach AASM: W, N1, N2, N3 (= R&K 3 + 4), REM; ``?`` und ``Movement time``
entfallen.  Wach nur 30 min vor dem ersten und nach dem letzten Schlafepoch (wie
DeepSleepNet).  Z-Standardisierung je Nacht.  **Split nach Personen**, fest gezogen
(Seed 0): 13 train / 3 val / 4 test, keine Person in zwei Splits.

**PTB-XL** (``ptbxl100.npz``): 12 Kanaele, 100 Hz, 10 s (L = 1000).  Offizielle Folds:
1-8 train, 9 val, 10 test (patientenrein laut PTB-XL).  Standardisierung mit Mittelwert
und Streuung der Trainingsfolds (ein Skalar, wie Strodthoff et al. 2020).  Labels:
``y_super`` (5 Superklassen, mehrfach) und ``y_rhythm`` (Rhythmuscodes mit >= 50 EKGs).

    python analysis/seq_prepare.py sleep_edf
    python analysis/seq_prepare.py ptbxl
"""
from __future__ import annotations

import ast, csv, datetime, hashlib, json, re, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import DATA  # noqa: E402

RAW, OUT = DATA / "raw", DATA / "seq"


# =========================================================================== EDF
def read_edf(path: Path, want: tuple[str, ...] | None = None):
    """Minimaler EDF/EDF+-Leser.  Gibt Header und {Label: physikalisches Signal} zurueck.

    Bei ``want`` werden nur diese Kanaele skaliert; ``EDF Annotations`` kommt als Bytes.
    """
    raw = Path(path).read_bytes()
    f = lambda a, b: raw[a:b].decode("latin-1").strip()
    hdr = dict(start=f(168, 176) + " " + f(176, 184), n_header=int(f(184, 192)),
               n_records=int(f(236, 244)), rec_dur=float(f(244, 252)), ns=int(f(252, 256)))
    ns, off = hdr["ns"], 256
    fields = {}
    for name, width in (("label", 16), ("transducer", 80), ("dim", 8), ("pmin", 8), ("pmax", 8),
                        ("dmin", 8), ("dmax", 8), ("prefilter", 80), ("nsamp", 8), ("res", 32)):
        fields[name] = [raw[off + i * width: off + (i + 1) * width].decode("latin-1").strip()
                        for i in range(ns)]
        off += ns * width
    nsamp = [int(v) for v in fields["nsamp"]]
    rec_len = sum(nsamp)
    n_rec = hdr["n_records"]
    data = np.frombuffer(raw, dtype="<i2", count=n_rec * rec_len,
                         offset=hdr["n_header"]).reshape(n_rec, rec_len)
    out, start = {}, 0
    for i, lab in enumerate(fields["label"]):
        seg = data[:, start:start + nsamp[i]]
        start += nsamp[i]
        if lab == "EDF Annotations":
            out[lab] = seg.tobytes()
            continue
        if want is not None and lab not in want:
            continue
        pmin, pmax = float(fields["pmin"][i]), float(fields["pmax"][i])
        dmin, dmax = float(fields["dmin"][i]), float(fields["dmax"][i])
        scale = (pmax - pmin) / (dmax - dmin)
        out[lab] = ((seg.reshape(-1).astype(np.float64) - dmin) * scale + pmin)
    hdr["fs"] = {lab: nsamp[i] / hdr["rec_dur"] if hdr["rec_dur"] > 0 else 0.0
                 for i, lab in enumerate(fields["label"])}
    hdr["dim"] = dict(zip(fields["label"], fields["dim"]))
    return hdr, out


_TAL = re.compile(rb"([+-]\d+(?:\.\d*)?)(?:\x15(\d+(?:\.\d*)?))?\x14([^\x00]*?)\x14", re.S)


def read_annotations(tal: bytes):
    """EDF+-TALs -> [(onset_s, dauer_s, text)], ohne die leeren Zeitmarken je Record."""
    out = []
    for m in _TAL.finditer(tal):
        text = m.group(3).decode("latin-1").strip("\x14").strip()
        if text:
            out.append((float(m.group(1)), float(m.group(2) or 0.0), text))
    return out


def _start(hdr) -> datetime.datetime:
    d, t = hdr["start"].split()
    dd, mm, yy = (int(v) for v in d.split("."))
    h, mi, s = (int(v) for v in t.split("."))
    return datetime.datetime(1900 + yy if yy >= 85 else 2000 + yy, mm, dd, h, mi, s)


# ======================================================================= Sleep-EDF
STAGES = ["W", "N1", "N2", "N3", "REM"]
_STAGE = {"Sleep stage W": 0, "Sleep stage 1": 1, "Sleep stage 2": 2, "Sleep stage 3": 3,
          "Sleep stage 4": 3, "Sleep stage R": 4}
EPOCH_S, WAKE_EDGE_EPOCHS = 30, 60
CHANNEL = "EEG Fpz-Cz"


def sleep_recording(psg: Path, hyp: Path):
    hdr, sig = read_edf(psg, want=(CHANNEL,))
    fs = hdr["fs"][CHANNEL]
    assert fs == 100, fs
    x = sig[CHANNEL]
    hhdr, hsig = read_edf(hyp)
    shift = (_start(hhdr) - _start(hdr)).total_seconds()
    ep_len = int(EPOCH_S * fs)
    labels = np.full(len(x) // ep_len, -1, dtype=np.int8)
    for onset, dur, text in read_annotations(hsig["EDF Annotations"]):
        if text not in _STAGE:
            continue                                  # '?', 'Movement time' -> -1
        first = int(round((onset + shift) / EPOCH_S))
        n = int(round(dur / EPOCH_S))
        labels[max(first, 0):min(first + n, len(labels))] = _STAGE[text]
    sleep = np.flatnonzero(labels > 0)
    lo = max(sleep[0] - WAKE_EDGE_EPOCHS, 0)
    hi = min(sleep[-1] + WAKE_EDGE_EPOCHS, len(labels) - 1)
    keep = np.arange(lo, hi + 1)
    keep = keep[labels[keep] >= 0]
    epochs = x[:len(labels) * ep_len].reshape(len(labels), ep_len)[keep]
    mu, sd = float(epochs.mean()), float(epochs.std())
    return ((epochs - mu) / sd).astype(np.float16), labels[keep], dict(
        mean_uV=mu, std_uV=sd, n_epochs=int(len(keep)), unit=hdr["dim"][CHANNEL],
        start=hdr["start"], hyp_shift_s=shift)


def prepare_sleep_edf() -> Path:
    root = RAW / "sleep-edf" / "sleep-cassette"
    psgs = sorted(root.glob("SC4*-PSG.edf"))
    hyps = {p.name[:6]: p for p in root.glob("SC4*-Hypnogram.edf")}
    subjects = sorted({int(p.name[3:5]) for p in psgs})
    assert len(psgs) == 39 and len(subjects) == 20, (len(psgs), len(subjects))
    perm = np.random.default_rng(0).permutation(subjects)
    role = {int(s): 2 for s in perm[:4]} | {int(s): 1 for s in perm[4:7]} | \
           {int(s): 0 for s in perm[7:]}
    xs, ys, subj, night, split, recs = [], [], [], [], [], {}
    for p in psgs:
        s, n = int(p.name[3:5]), int(p.name[5])
        x, y, info = sleep_recording(p, hyps[p.name[:6]])
        xs.append(x); ys.append(y)
        subj.append(np.full(len(y), s, np.int8)); night.append(np.full(len(y), n, np.int8))
        split.append(np.full(len(y), role[s], np.int8))
        recs[p.name[:6]] = info
        print(f"  {p.name[:6]}  Person {s:2d} Nacht {n}  {len(y):5d} Epochen  "
              f"{['train', 'val', 'test'][role[s]]}", flush=True)
    y = np.concatenate(ys)
    sp = np.concatenate(split)
    meta = dict(name="sleepedf20", source="Sleep-EDF Expanded 1.0.0, sleep-cassette SC4000-SC4192",
                channel=CHANNEL, fs=100, epoch_s=EPOCH_S, classes=STAGES,
                tasks={"stage": dict(type="single", key="y_stage", classes=STAGES)},
                split_rule="personenrein, np.random.default_rng(0).permutation der 20 Personen: "
                           "4 test / 3 val / 13 train",
                subjects={k: sorted(int(s) for s, r in role.items() if r == v)
                          for k, v in (("train", 0), ("val", 1), ("test", 2))},
                wake_edge_min=WAKE_EDGE_EPOCHS * EPOCH_S // 60,
                normalization="z-Standardisierung je Nacht", recordings=recs,
                counts={k: np.bincount(y[sp == v], minlength=5).tolist()
                        for k, v in (("train", 0), ("val", 1), ("test", 2))})
    return save("sleepedf20", x=np.concatenate(xs)[:, None, :], split=sp, y_stage=y,
                subject=np.concatenate(subj), night=np.concatenate(night), meta=meta)


# ========================================================================== PTB-XL
SUPER = ["CD", "HYP", "MI", "NORM", "STTC"]


def read_wfdb(base: Path) -> np.ndarray:
    """WFDB-Format 16 (int16, verschraenkt) -> (Kanaele, Samples) in mV."""
    lines = [l for l in base.with_suffix(".hea").read_text().splitlines()
             if l.strip() and not l.startswith("#")]
    n_sig, _fs, n_samp = (int(float(v)) for v in lines[0].split()[1:4])
    gains, zeros = [], []
    for l in lines[1:1 + n_sig]:
        parts = l.split()
        assert parts[1] == "16", parts[1]
        m = re.match(r"([\d.eE+-]+)(?:\((-?\d+)\))?", parts[2])
        gains.append(float(m.group(1)))
        zeros.append(float(m.group(2)) if m.group(2) is not None else float(parts[4]))
    d = np.fromfile(base.with_suffix(".dat"), dtype="<i2").reshape(n_samp, n_sig)
    return ((d - np.array(zeros)) / np.array(gains)).T


def prepare_ptbxl() -> Path:
    root = RAW / "ptbxl"
    with open(root / "scp_statements.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    key = next(iter(rows[0]))                               # erste, unbenannte Spalte
    diag = {r[key]: r["diagnostic_class"] for r in rows if r["diagnostic"] == "1.0"}
    rhythm_codes = {r[key] for r in rows if r["rhythm"] == "1.0"}
    with open(root / "ptbxl_database.csv", newline="", encoding="utf-8") as f:
        db = list(csv.DictReader(f))
    codes = [ast.literal_eval(r["scp_codes"]) for r in db]
    rcount = {c: sum(c in cs for cs in codes) for c in rhythm_codes}
    rhythm = sorted(c for c, n in rcount.items() if n >= 50)

    n = len(db)
    x = np.zeros((n, 12, 1000), np.float32)
    for i, r in enumerate(db):
        x[i] = read_wfdb(root / r["filename_lr"])
        if (i + 1) % 5000 == 0:
            print(f"  {i + 1}/{n} EKGs gelesen", flush=True)
    fold = np.array([int(r["strat_fold"]) for r in db], np.int8)
    split = np.where(fold <= 8, 0, np.where(fold == 9, 1, 2)).astype(np.int8)
    y_super = np.array([[any(diag.get(c) == k for c in cs) for k in SUPER] for cs in codes],
                       np.uint8)
    y_rhythm = np.array([[c in cs for c in rhythm] for cs in codes], np.uint8)
    mu, sd = float(x[split == 0].mean()), float(x[split == 0].std())
    x = ((x - mu) / sd).astype(np.float16)
    meta = dict(name="ptbxl100", source="PTB-XL 1.0.3, records100", fs=100, seconds=10,
                leads=["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"],
                tasks={"super": dict(type="multi", key="y_super", classes=SUPER),
                       "rhythm": dict(type="multi", key="y_rhythm", classes=rhythm)},
                split_rule="strat_fold 1-8 train, 9 val, 10 test (offizielle Empfehlung)",
                normalization=dict(rule="ein Skalar aus den Trainingsfolds", mean_mV=mu, std_mV=sd),
                label_rule="alle SCP-Codes unabhaengig vom Likelihood-Wert (wie Strodthoff et al.); "
                           "EKGs ohne Label einer Aufgabe werden dort beim Training ausgelassen",
                counts={t: {k: m[split == v].sum(0).tolist() for k, v in
                            (("train", 0), ("val", 1), ("test", 2))}
                        for t, m in (("super", y_super), ("rhythm", y_rhythm))},
                unlabeled={t: {k: int((m[split == v].sum(1) == 0).sum()) for k, v in
                               (("train", 0), ("val", 1), ("test", 2))}
                           for t, m in (("super", y_super), ("rhythm", y_rhythm))})
    return save("ptbxl100", x=x, split=split, y_super=y_super, y_rhythm=y_rhythm,
                ecg_id=np.array([int(r["ecg_id"]) for r in db], np.int32),
                patient_id=np.array([int(float(r["patient_id"])) for r in db], np.int32),
                meta=meta)


# ======================================================================= Ausgabe
def save(name: str, meta: dict, **arrays) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    meta["array_md5"] = {k: hashlib.md5(np.ascontiguousarray(v).tobytes()).hexdigest()
                         for k, v in arrays.items()}
    meta["sizes"] = {k: int((arrays["split"] == v).sum()) for k, v in
                     (("train", 0), ("val", 1), ("test", 2))}
    path = OUT / f"{name}.npz"
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, meta=np.array(json.dumps(meta)), **arrays)
    tmp.replace(path)
    print(f"-> {path}  {arrays['x'].shape}  {meta['sizes']}", flush=True)
    return path


if __name__ == "__main__":
    for w in sys.argv[1:] or ["sleep_edf", "ptbxl"]:
        {"sleep_edf": prepare_sleep_edf, "ptbxl": prepare_ptbxl}[w]()
