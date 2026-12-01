"""Selbsttests fuer die Zeitreihen-Experimente: HornSeq, CNN1D, EDF-/WFDB-Leser.

    python analysis/test_seq.py
"""
import math, sys, tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import add_models_to_syspath  # noqa: E402
add_models_to_syspath()
from cnn1d import CNN1D, width_for_params  # noqa: E402
from horn_seq import HornSeq, max_hz, omega_for_hz  # noqa: E402
import seq_prepare as SP  # noqa: E402

OK, FAIL = 0, 0


def check(name, cond, info=""):
    global OK, FAIL
    if cond:
        OK += 1; print(f"  [ok]   {name}")
    else:
        FAIL += 1; print(f"  [FAIL] {name}  {info}")


print("=== 1. HornSeq: Shapes, alle Zellen und Readouts ===")
for c, length, p in ((1, 300, 2), (12, 100, 1)):
    for cell in ("dho", "inertia", "leaky", "residual"):
        for ro in ("last", "power"):
            m = HornSeq(num_input=c, num_output=5, seq_len=length, patch_len=p, num_nodes=16,
                        cell=cell, readout=ro, init_seed=0)
            out = m(torch.randn(3, c, length))
            check(f"C={c:2d} {cell:8}/{ro:5} logits (3,5), endlich",
                  tuple(out.shape) == (3, 5) and torch.isfinite(out).all().item(), str(out.shape))

print("\n=== 2. Leiter: identische Parameterzahl, T = L / patch_len ===")
counts = {cell: sum(q.numel() for q in HornSeq(1, 5, 3000, 2, 128, cell=cell).parameters())
          for cell in ("dho", "inertia", "leaky", "residual")}
check("alle vier Zellen gleich viele Parameter", len(set(counts.values())) == 1, str(counts))
check("T = 3000 / 2 = 1500", HornSeq(1, 5, 3000, 2, 16).num_timesteps == 1500)

print("\n=== 3. Gradienten: nur die erwarteten Parameter sind tot ===")
expect_dead = {"dho": set(), "inertia": {"intrinsics.omega_raw"},
               "leaky": {"intrinsics.omega_raw"},
               "residual": {"intrinsics.omega_raw", "intrinsics.gamma_raw"}}
for cell, dead in expect_dead.items():
    m = HornSeq(num_input=2, num_output=5, seq_len=64, patch_len=2, num_nodes=16, cell=cell,
                init_seed=0)
    m(torch.randn(4, 2, 64)).sum().backward()
    no_grad = {n for n, q in m.named_parameters() if q.grad is None or q.grad.abs().sum() == 0}
    check(f"{cell:8} ohne Gradient: {sorted(no_grad) or '-'}", no_grad == dead,
          f"erwartet {sorted(dead)}")

print("\n=== 4. Stabilitaet ueber einen langen Unroll (T = 1500) ===")
m = HornSeq(1, 5, 3000, 2, 32, cell="dho", omega_min=omega_for_hz(0.5, 100, 2),
            omega_max=omega_for_hz(15, 100, 2), init_seed=0)
check("frac_stable = 1 bei Initialisierung", m.diagnostics()["frac_stable"] == 1.0)
out = m(torch.randn(2, 1, 3000) * 3)
check("Ausgabe endlich nach 1500 Schritten", torch.isfinite(out).all().item())
hz = m.diagnostics()["omega_median"] * 100 / (2 * math.pi * 2)
check(f"omega-Median im Band 0,5-15 Hz ({hz:.2f} Hz)", 0.5 <= hz <= 15)
check("max_hz(100, 2) ~ 15,6 Hz", abs(max_hz(100, 2) - 15.6) < 0.2, f"{max_hz(100, 2):.2f}")
check("max_hz(100, 10) ~ 3,1 Hz (Backlog-Vorschlag p=10 zu grob)", max_hz(100, 10) < 3.2)

print("\n=== 5. DHO-Knoten reagiert frequenzselektiv (lineares Regime) ===")
# Knoten ohne Rueckkopplung, kleine Daempfung, Power-Readout ueber den echten forward:
# Anregung auf der diskreten Eigenfrequenz theta >> Anregung abseits.
m = HornSeq(1, 1, 2000, 1, 8, cell="dho", intrinsics="homogeneous", omega=0.5, gamma=0.005,
            alpha=0.01, gain_rec=0.0, readout="power", init_seed=0)
m.head = torch.nn.Identity()
with torch.no_grad():
    m.i2h.weight.fill_(1.0); m.i2h.bias.zero_()
    _, om2, dec = m._coefficients()
    d, w2 = dec[0, 0].item(), om2[0, 0].item()
    theta = math.acos((1 + d - w2) / (2 * math.sqrt(d)))   # Eigenwerte sqrt(d) e^{+-i theta}
    t = torch.arange(2000.0)
    power = {w: (m((0.1 * torch.sin(w * t)).view(1, 1, -1)).exp() - 1e-6).mean().item()
             for w in (theta, theta / 2, theta * 2)}
check(f"Leistung bei theta={theta:.3f}: {power[theta]:.2e} > 10x abseits "
      f"({power[theta / 2]:.2e}, {power[theta * 2]:.2e})",
      power[theta] > 10 * max(power[theta / 2], power[theta * 2]))

print("\n=== 6. CNN1D: Breite nach Parameterzahl ===")
target = counts["dho"]
w = width_for_params(target, 1, 5)
n = sum(q.numel() for q in CNN1D(1, 5, w).parameters())
check(f"Breite {w}: {n} Parameter vs. Ziel {target} (< 5 %)", abs(n - target) / target < 0.05)
check("CNN1D Ausgabe (3,5)", tuple(CNN1D(12, 5, 8)(torch.randn(3, 12, 1000)).shape) == (3, 5))

print("\n=== 7. EDF-Leser: synthetische Datei mit bekannten Werten ===")


def write_edf(path, signals, rec_dur, annotations=None, start="01.02.89 23.10.00"):
    """Schreibt eine EDF(+)-Datei: signals = [(label, fs, phys, pmin, pmax)]."""
    n_rec = int(len(signals[0][2]) / (signals[0][1] * rec_dur)) if signals else 1
    chans = []
    for lab, fs, phys, pmin, pmax in signals:
        ns = int(fs * rec_dur)
        dig = np.round((phys - pmin) / (pmax - pmin) * 65535 - 32768).astype("<i2")
        chans.append((lab, ns, dig.reshape(n_rec, ns), pmin, pmax, -32768, 32767))
    if annotations is not None:
        tal = b"+0\x14\x14\x00" + b"".join(
            f"+{o:g}\x15{d:g}\x14{t}\x14\x00".encode("latin-1") for o, d, t in annotations)
        ns = (len(tal) + 1) // 2 + 1
        buf = np.zeros(ns * 2, np.uint8); buf[:len(tal)] = np.frombuffer(tal, np.uint8)
        chans.append(("EDF Annotations", ns, buf.view("<i2").reshape(1, ns), -1, 1, -32768, 32767))
        n_rec = 1
    ns_all = len(chans)
    pad = lambda s, n: str(s).ljust(n)[:n].encode("latin-1")
    hdr = (pad("0", 8) + pad("x", 80) + pad("y", 80) + pad(start[:8], 8) + pad(start[9:], 8)
           + pad(256 * (1 + ns_all), 8) + pad("EDF+C" if annotations else "", 44)
           + pad(n_rec, 8) + pad(rec_dur, 8) + pad(ns_all, 4))
    for field, vals in (("label", [c[0] for c in chans]), ("tr", [""] * ns_all),
                        ("dim", ["uV"] * ns_all), ("pmin", [c[3] for c in chans]),
                        ("pmax", [c[4] for c in chans]), ("dmin", [c[5] for c in chans]),
                        ("dmax", [c[6] for c in chans]), ("pf", [""] * ns_all),
                        ("ns", [c[1] for c in chans]), ("res", [""] * ns_all)):
        width = dict(label=16, tr=80, dim=8, pmin=8, pmax=8, dmin=8, dmax=8, pf=80, ns=8, res=32)[field]
        hdr += b"".join(pad(v, width) for v in vals)
    body = b"".join(np.concatenate([c[2][r] for c in chans]).tobytes() for r in range(n_rec))
    Path(path).write_bytes(hdr + body)


with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    rng = np.random.default_rng(0)
    eeg = rng.normal(0, 30, 100 * 30 * 8)                  # 8 Epochen a 30 s bei 100 Hz
    slow = rng.normal(0, 1, 30 * 8)                          # 1-Hz-Kanal dazwischen
    write_edf(tmp / "SC4991E0-PSG.edf", [("EEG Fpz-Cz", 100, eeg, -200, 200),
                                          ("Resp oro-nasal", 1, slow, -5, 5)], rec_dur=30)
    hdr, sig = SP.read_edf(tmp / "SC4991E0-PSG.edf", want=("EEG Fpz-Cz",))
    q = 400 / 65535
    check("EEG-Kanal zurueckgelesen (Quantisierung)", np.abs(sig["EEG Fpz-Cz"] - np.clip(eeg, -200, 200)).max() < q,
          f"max Fehler {np.abs(sig['EEG Fpz-Cz'] - eeg).max():.4f}")
    check("Abtastraten je Kanal", hdr["fs"] == {"EEG Fpz-Cz": 100.0, "Resp oro-nasal": 1.0}, str(hdr["fs"]))
    ann = [(0, 60, "Sleep stage W"), (60, 90, "Sleep stage 2"), (150, 30, "Sleep stage 4"),
           (180, 30, "Movement time"), (210, 30, "Sleep stage R")]
    write_edf(tmp / "SC4991EC-Hypnogram.edf", [], rec_dur=0, annotations=ann)
    hh, hs = SP.read_edf(tmp / "SC4991EC-Hypnogram.edf")
    check("Annotationen zurueckgelesen", SP.read_annotations(hs["EDF Annotations"]) ==
          [(float(o), float(d), t) for o, d, t in ann], str(SP.read_annotations(hs["EDF Annotations"])))
    x, y, info = SP.sleep_recording(tmp / "SC4991E0-PSG.edf", tmp / "SC4991EC-Hypnogram.edf")
    check("Stadien je Epoche: W W N2 N2 N2 N3 (Movement weg) REM", y.tolist() == [0, 0, 2, 2, 2, 3, 4],
          str(y.tolist()))
    check("Epochen (7, 3000), z-standardisiert", x.shape == (7, 3000)
          and abs(float(x.astype(np.float32).mean())) < 1e-2, str(x.shape))
    ep = eeg.reshape(8, 3000)[[0, 1, 2, 3, 4, 5, 7]]
    check("Epoche 6 ist die REM-Epoche (Index 7 im Signal)",
          np.allclose(x[6].astype(np.float32), ((ep - ep.mean()) / ep.std())[6], atol=2e-2))

print("\n=== 8. WFDB-Leser (Format 16) ===")
with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    d = np.random.default_rng(1).integers(-2000, 2000, (1000, 12)).astype("<i2")
    d.tofile(tmp / "00001_lr.dat")
    lines = ["00001_lr 12 100 1000"] + [f"00001_lr.dat 16 1000.0(0)/mV 16 0 {d[0, i]} 0 0 L{i}"
                                         for i in range(12)]
    (tmp / "00001_lr.hea").write_text("\n".join(lines) + "\n")
    x = SP.read_wfdb(tmp / "00001_lr")
    check("(12, 1000) in mV", x.shape == (12, 1000) and np.allclose(x, d.T / 1000.0))

print("\n=== 9. CUDA Graph: gleiche Gradienten wie eager, auch mit toten Parametern ===")
if not torch.cuda.is_available():
    print("  [skip] keine GPU")
else:
    import torch.nn.functional as F
    for cell in ("dho", "residual"):
        kw = dict(num_input=1, num_output=5, seq_len=200, patch_len=2, num_nodes=16, cell=cell,
                  init_seed=0)
        ref, m = HornSeq(**kw).cuda(), HornSeq(**kw).cuda()
        m.load_state_dict(ref.state_dict())
        x = torch.randn(8, 1, 200, device="cuda"); y = torch.randint(0, 5, (8,), device="cuda")
        F.cross_entropy(m(x), y).backward()                  # wie seq_train: tote Parameter finden
        dead = [n for n, q in m.named_parameters() if q.grad is None]
        for n, q in m.named_parameters():
            q.grad = None
            q.requires_grad_(n not in dead)
        gm = torch.cuda.make_graphed_callables(m, (x.clone(),), num_warmup_iters=3)
        for q in gm.parameters():
            q.grad = None
        F.cross_entropy(gm(x), y).backward(); F.cross_entropy(ref(x), y).backward()
        diff = max((a.grad - b.grad).abs().max().item() for (na, a), (_, b) in
                   zip(gm.named_parameters(), ref.named_parameters()) if na not in dead)
        check(f"{cell:8} Graph = eager (max |dGrad| {diff:.1e}), tot: {dead or '-'}", diff < 1e-6)
        gm.eval()
        with torch.no_grad():
            check(f"{cell:8} eval umgeht den Graphen (andere Batchgroesse geht)",
                  tuple(gm(torch.randn(3, 1, 200, device="cuda")).shape) == (3, 5))

print("\n=== 10. Protokoll: Matrix, Tags, Hash ===")
import seq_protocol as SPR  # noqa: E402
runs_exp = SPR.expected_runs()
check("90 Seed-Laeufe (2 x 9 x 5)", len(runs_exp) == 90, str(len(runs_exp)))
check("Joblisten-Zeilen eindeutig", len(set(SPR.job_lines())) == 90)
check("Such-Seed 0 nicht unter den Seeds", SPR.DEV_SEED not in SPR.SEEDS)
check("Tags eindeutig", len({SPR.final_tag(*k) for k in runs_exp}) == 90)
check("Hash stabil", SPR.protocol_sha256() == SPR.protocol_sha256())

print("\n=== 11. LR-Einfrieren (SEQ_PROTOKOLL.md §7) ===")
from seq_freeze import select_lr  # noqa: E402
c = lambda lr, val, st="complete": dict(lr=lr, val=val, status=st)
s = select_lr([c(1e-3, 0.60), c(1e-2, 0.70), c(1e-1, 0.90, "diverged")])
check("divergierter Lauf scheidet aus, 1e-2 gewaehlt", s["lr"] == 1e-2, str(s))
check("... und liegt nicht am Rand (1e-1 wurde gesucht)", not s["at_grid_edge"])
s = select_lr([c(1e-3, 0.70), c(3e-3, 0.70), c(1e-2, 0.60)])
check("Gleichstand -> kleinere LR (1e-3), am Rand vermerkt", s["lr"] == 1e-3 and s["at_grid_edge"], str(s))
s = select_lr([c(1e-3, float("nan")), c(3e-3, 0.50), c(1e-2, 0.40)])
check("NaN zaehlt nie", s["lr"] == 3e-3, str(s))
try:
    select_lr([c(1e-2, 0.9, "diverged")]); check("alles divergiert -> Fehler", False)
except ValueError:
    check("alles divergiert -> Fehler", True)

print("\n=== 12. Statistik: gepaartes t-Intervall und Aequivalenz ===")
import seq_report_final as SR  # noqa: E402
d = [0.03, 0.05, 0.02, 0.04, 0.06]                     # von Hand: Mittel 0,04, SE 0,00707
n, mu, lo, hi = SR.paired_ci(d, [0.0] * 5, 0.95)
check(f"95 %: 0,04 +- 2,776 x 0,00707 = [{lo:.4f}, {hi:.4f}]",
      abs(mu - 0.04) < 1e-12 and abs(lo - 0.02037) < 1e-4 and abs(hi - 0.05963) < 1e-4)
_, _, lo9, hi9 = SR.paired_ci(d, [0.0] * 5, 0.90)
check(f"90 %: t = 2,132 -> [{lo9:.4f}, {hi9:.4f}]", abs(lo9 - 0.02493) < 1e-4 and abs(hi9 - 0.05507) < 1e-4)
check("H1: Intervall > 0 -> gestuetzt", SR.verdict("H1", lo, hi, lo9, hi9) == "gestützt")
check("H1: Intervall ueber 0 -> nicht gestuetzt", SR.verdict("H1", -0.01, 0.02, -0.005, 0.01) == "nicht gestützt")
check("H2: 90-%-KI in +-0,02 -> gleichauf", SR.verdict("H2", -0.025, 0.012, -0.018, 0.01).startswith("gleichauf"))
check("H2: 90-%-KI ragt hinaus -> nicht aequivalent",
      "nicht äquivalent" in SR.verdict("H2", -0.04, -0.01, -0.035, -0.015))

print("\n=== 13. Auswertung: Abbruchregeln und Durchlauf mit eingepflanztem Effekt ===")
check("ohne Laeufe: 90 fehlen", sum(p.startswith("fehlt") for p in SR.problems({})) == 90)


def fake_runs(effect=0.05):
    rng, out = np.random.default_rng(0), {}
    for ds, mk, sd in SPR.expected_runs():
        prim = SPR.DATASETS[ds]["primary"]
        base = 0.70 + (effect if mk == "dho_power" else 0.0) + rng.normal(0, 0.005)
        test = {prim: base, **{m: 0.5 + rng.normal(0, 0.01) for m in SPR.DATASETS[ds]["secondary"]}}
        r = dict(status="complete", schema_version=SPR.SCHEMA_VERSION,
                 protocol_sha256=SPR.protocol_sha256(), model_key=mk, test=test,
                 dataset=dict(file_md5=SPR.DATASETS[ds]["file_md5"]),
                 environment=dict(git=dict(commit="abcdef0", dirty=False), gpu_name="RTX 3080"),
                 training=dict(epoch_s_median=0.8 if mk == "cnn1d" else 12.0, peak_vram_gb=1.0),
                 config=dict(dataset=ds, seed=sd, lr=0.01, params=dict(allocated_trainable=17797),
                             macs=dict(total=25_000_000), cuda_graph=mk != "cnn1d", protocol={},
                             model_cfg=dict(omega_min=0.063, omega_max=1.885, num_nodes=128, patch_len=2)))
        if ds == "sleepedf20":
            r["test_per_subject"] = {str(p): {prim: base} for p in (2, 4, 6, 19)}
        if mk.startswith("dho"):
            r["intrinsics_best"] = dict(omega_hz=list(np.linspace(0.5, 14, 128)),
                                        zeta=list(np.full(128, 0.03)), fs=100.0, patch_len=2)
        out[(ds, mk, sd)] = r
    return out


fr = fake_runs()
check("vollstaendige, saubere Matrix: keine Probleme", SR.problems(fr) == [], str(SR.problems(fr)[:3]))
bad = dict(fr); k0 = next(iter(bad)); bad[k0] = dict(bad[k0], protocol_sha256="x" * 64)
check("falscher Protokoll-Hash wird erkannt", any("Protokoll-Hash" in p for p in SR.problems(bad)))
bad[k0] = dict(fr[k0], environment=dict(git=dict(commit="x", dirty=True)))
check("unsauberer Arbeitsbaum wird erkannt", any("nicht sauber" in p for p in SR.problems(bad)))
text = SR.report(fr, preliminary=False)
h1 = [l for l in text.splitlines() if "**H1**" in l]
check("eingepflanzter Effekt (+0,05) -> H1 auf beiden Datensaetzen gestuetzt",
      len(h1) == 2 and all("gestützt" in l and "nicht gestützt" not in l for l in h1), "\n".join(h1))
h2 = [l for l in text.splitlines() if "**H2**" in l]
check("H2 mit +0,05 -> HORN besser, nicht aequivalent",
      len(h2) == 2 and all("HORN besser" in l for l in h2), "\n".join(h2))

print("\n=== 14. Protokoll-Modus von seq_train: Seeds und --force ===")
import seq_train as STR  # noqa: E402
for argv, why in ((["--seed", "0"], "Such-Seed 0"), (["--seed", "1", "--force"], "--force")):
    try:
        STR.apply_protocol(STR.parse(["--protocol", "--dataset", "sleepedf20", "--model", "dho"] + argv))
        check(f"{why} wird abgelehnt", False)
    except SystemExit:
        check(f"{why} wird abgelehnt", True)

print(f"\n{OK} ok, {FAIL} fehlgeschlagen")
raise SystemExit(1 if FAIL else 0)
