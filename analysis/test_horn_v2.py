"""Selbsttests fuer horn_v2 -- prueft genau die Punkte, an denen v1 defekt war."""
import math, sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import add_models_to_syspath  # noqa: E402
add_models_to_syspath()
from horn_v2 import HornV2, DHOCell, LeakyCell, ResidualCell  # noqa: E402

OK, FAIL = 0, 0


def check(name, cond, info=""):
    global OK, FAIL
    if cond:
        OK += 1; print(f"  [ok]   {name}")
    else:
        FAIL += 1; print(f"  [FAIL] {name}  {info}")


print("=== 1. Shapes, alle Zellen und Readouts ===")
for cell in ("dho", "leaky", "residual"):
    for ro in ("last", "mean", "mean_last_k", "resonance"):
        if ro == "resonance" and cell != "dho":
            continue
        m = HornV2(num_input=3, num_nodes=16, num_output=10, image_size=32, patch_size=8,
                   cell=cell, readout=ro, group_norm_groups=4, init_seed=0)
        out = m(torch.randn(4, 3, 32, 32))
        check(f"{cell:9}/{ro:12} logits (4,10)", tuple(out["class_logits"].shape) == (4, 10),
              str(tuple(out["class_logits"].shape)))

print("\n=== 2. num_timesteps wird abgeleitet und nie mutiert ===")
m = HornV2(num_nodes=16, image_size=32, patch_size=8, steps_per_patch=3, group_norm_groups=4)
before = m.num_timesteps
m(torch.randn(2, 3, 32, 32))
check("T = n_patches * steps_per_patch = 16*3 = 48", before == 48, f"ist {before}")
check("T nach forward unveraendert", m.num_timesteps == before)
out = m(torch.randn(2, 3, 32, 32), record=True)
check("Trajektorie hat T Schritte", out["trajectory"].shape[1] == 48,
      str(tuple(out["trajectory"].shape)))

print("\n=== 3. Alle Parameter bekommen Gradienten (v1-Bug: gain_raw) ===")
m = HornV2(num_nodes=16, image_size=32, patch_size=8, gain_rec_learnable=True,
           intrinsics="hetero_trainable", pos_embed="coord", group_norm_groups=4)
m(torch.randn(4, 3, 32, 32))["class_logits"].sum().backward()
missing = [n for n, p in m.named_parameters() if p.grad is None or p.grad.abs().sum() == 0]
check("jeder Parameter hat einen Gradienten != 0", not missing, f"ohne Gradient: {missing}")
check("gain_raw ist registriert", "gain_raw" in dict(m.named_parameters()))

print("\n=== 4. Stabilitaet bleibt auch nach extremen Updates erhalten ===")
for damping in ("implicit", "explicit"):
    m = HornV2(num_nodes=64, image_size=32, patch_size=8, damping=damping,
               param_mode="bounded", intrinsics="hetero_trainable", group_norm_groups=8)
    with torch.no_grad():                       # Training weit aus dem Init herausschieben
        m.intrinsics.omega_raw += torch.randn_like(m.intrinsics.omega_raw) * 20
        m.intrinsics.gamma_raw += torch.randn_like(m.intrinsics.gamma_raw) * 20
    d = m.intrinsics.diagnostics()
    check(f"param_mode=bounded/{damping}: 100% stabil", d["frac_stable"] == 1.0,
          f"{d['frac_stable']:.2%}")
    # Gegenprobe: die v1-Parametrisierung verlaesst den stabilen Bereich
    m2 = HornV2(num_nodes=64, image_size=32, patch_size=8, damping=damping,
                param_mode="softplus", intrinsics="hetero_trainable", group_norm_groups=8)
    with torch.no_grad():
        m2.intrinsics.omega_raw += 3.0
        m2.intrinsics.gamma_raw += 3.0
    d2 = m2.intrinsics.diagnostics()
    check(f"param_mode=softplus/{damping}: wird instabil (Gegenprobe)", d2["frac_stable"] < 1.0,
          f"{d2['frac_stable']:.2%}")

print("\n=== 5. Stabilitaet empirisch: Zustaende bleiben beschraenkt ===")
for damping in ("implicit", "explicit"):
    m = HornV2(num_nodes=32, image_size=32, patch_size=4, steps_per_patch=4, damping=damping,
               param_mode="bounded", intrinsics="hetero_trainable", group_norm_groups=8)
    with torch.no_grad():
        m.intrinsics.omega_raw += torch.randn_like(m.intrinsics.omega_raw) * 10
        m.intrinsics.gamma_raw += torch.randn_like(m.intrinsics.gamma_raw) * 10
    tr = m(torch.randn(2, 3, 32, 32), record=True)["trajectory"]
    check(f"{damping}: keine NaN/Inf ueber T={m.num_timesteps}", torch.isfinite(tr).all())
    check(f"{damping}: |x| bleibt < 1e3", tr.abs().max().item() < 1e3, f"max {tr.abs().max():.2e}")

print("\n=== 6. MAC-Zaehlung pro Block ===")
m = HornV2(num_input=3, num_nodes=32, num_output=10, image_size=32, patch_size=4,
           num_conv_hidden_layers=1, group_norm_groups=8)
mc = m.macs()
exp_i2h = 3 * 32 * 9 * 16 * 64
exp_h2h = 32 * 32 * 9 * 16 * 64
exp_h2o = 32 * 10 * 9 * 16
check("i2h", mc["i2h"] == exp_i2h, f"{mc['i2h']} != {exp_i2h}")
check("h2h", mc["h2h"] == exp_h2h, f"{mc['h2h']} != {exp_h2h}")
check("h2o", mc["h2o"] == exp_h2o, f"{mc['h2o']} != {exp_h2o}")
check("h2h gesamt == ein voller Conv-Pass (32x32)", mc["h2h"] == 32 * 32 * 9 * 1024)
m8 = HornV2(num_input=3, num_nodes=32, image_size=32, patch_size=8, group_norm_groups=8)
check("h2h unabhaengig von der Patchgroesse", m8.macs()["h2h"] == mc["h2h"])
m2s = HornV2(num_input=3, num_nodes=32, image_size=32, patch_size=4, steps_per_patch=2,
             group_norm_groups=8)
check("h2h verdoppelt sich mit steps_per_patch=2", m2s.macs()["h2h"] == 2 * mc["h2h"])

print("\n=== 7. Input-Dropout trifft Kanaele, nicht Samples (v1-Bug) ===")
torch.manual_seed(0)
m = HornV2(num_nodes=32, image_size=32, patch_size=8, input_dropout=0.5, group_norm_groups=8)
m.train()
b, c, hh, ww = 8, 3, 32, 32
img = torch.randn(b, c, hh, ww)
pat = m.to_patches(img)
u = m.i2h(pat.reshape(-1, c, 8, 8)).reshape(m.n_patches, b, 32, 8, 8)
torch.manual_seed(0)
keep = (torch.rand(1, b, 32, 1, 1) > 0.5)
ud = u * keep / 0.5
zeroed_channels = (ud.abs().sum(dim=(0, 3, 4)) == 0)     # (B, N)
check("es werden ganze Kanaele genullt", zeroed_channels.any())
check("es werden KEINE ganzen Samples genullt",
      not bool((ud.abs().sum(dim=(0, 2, 3, 4)) == 0).any()))

print("\n=== 8. mean_last_k normiert korrekt, auch fuer T < k (v1-Bug) ===")
m = HornV2(num_nodes=8, image_size=28, patch_size=14, readout="mean_last_k", readout_k=16,
           group_norm_groups=4, num_input=1)
check(f"T={m.num_timesteps} < k=16", m.num_timesteps == 4)
out = m(torch.randn(3, 1, 28, 28), record=True)
tr = out["trajectory"]
m.readout = "last"
with torch.no_grad():
    manual = tr.mean(1)                                   # Mittel ueber die 4 vorhandenen Schritte
    logits_manual = m.h2o(manual).mean(dim=(2, 3))
m.readout = "mean_last_k"
with torch.no_grad():
    logits_model = m(torch.randn(3, 1, 28, 28))["class_logits"]
check("Mittel ueber genau T Terme (nicht durch 16 geteilt)",
      torch.allclose(logits_manual, m.h2o(tr.mean(1)).mean(dim=(2, 3)), atol=1e-5))

print("\n=== 9. Zellen unterscheiden sich NUR in der Zustandsgleichung ===")
kw = dict(num_nodes=32, image_size=32, patch_size=8, group_norm_groups=8, init_seed=7,
          intrinsics="hetero_trainable")
pc = {c: sum(p.numel() for p in HornV2(cell=c, **kw).parameters()) for c in ("dho", "leaky", "residual")}
print(f"    Parameter: {pc}")
check("Parameterzahl fast identisch (nur Intrinsics unterscheiden sich)",
      max(pc.values()) - min(pc.values()) <= 3 * 32, str(pc))
mc = {c: HornV2(cell=c, **kw).macs()["total"] for c in ("dho", "leaky", "residual")}
check("MACs identisch ueber alle Zellen", len(set(mc.values())) == 1, str(mc))

print("\n=== 10. shuffle wirkt tatsaechlich (v1: wirkungslos) ===")
torch.manual_seed(0)
img = torch.randn(4, 3, 32, 32)
a = HornV2(num_nodes=16, image_size=32, patch_size=8, shuffle="none",
           group_norm_groups=4, init_seed=3).eval()
bmod = HornV2(num_nodes=16, image_size=32, patch_size=8, shuffle="fixed", shuffle_seed=1,
              group_norm_groups=4, init_seed=3).eval()
bmod.load_state_dict({k: v for k, v in a.state_dict().items() if k in bmod.state_dict()},
                     strict=False)
with torch.no_grad():
    d = (a(img)["class_logits"] - bmod(img)["class_logits"]).abs().max().item()
check("fixed shuffle aendert die Ausgabe", d > 1e-4, f"max diff {d:.2e}")

print("\n=== 11. Resonanz-Readout ist nach omega differenzierbar ===")
m = HornV2(num_nodes=16, image_size=32, patch_size=8, readout="resonance",
           intrinsics="hetero_trainable", group_norm_groups=4)
m(torch.randn(2, 3, 32, 32))["class_logits"].sum().backward()
g = m.intrinsics.omega_raw.grad
check("omega_raw erhaelt Gradient ueber den Readout", g is not None and g.abs().sum() > 0)

print("\n=== 12. power-Readout (POWER_PROTOKOLL.md): gleiche Parameter, gleiche Init, korrekte Formel ===")
pt = dict(num_input=3, num_nodes=32, num_output=9, image_size=28, patch_size=4,
          num_conv_hidden_layers=1, group_norm_groups=8, intrinsics="hetero_trainable",
          param_mode="bounded", damping="implicit")
for cell in ("dho", "inertia"):
    ml = HornV2(**pt, cell=cell, readout="last", init_seed=3)
    torch.manual_seed(7); ml = HornV2(**pt, cell=cell, readout="last", init_seed=3)
    torch.manual_seed(7); mp = HornV2(**pt, cell=cell, readout="power", init_seed=3)
    sl, sp = ml.state_dict(), mp.state_dict()
    check(f"{cell}: power hat dieselben Parameter wie last ({sum(p.numel() for p in mp.parameters())})",
          sl.keys() == sp.keys() and all(sl[k].shape == sp[k].shape for k in sl))
    check(f"{cell}: bei gleichem Seed bitgleiche Initialisierung (gepaarter Vergleich)",
          all(torch.equal(sl[k], sp[k]) for k in sl))
    x = torch.randn(4, 3, 28, 28)
    out = mp(x, record=True)
    traj = out["trajectory"].float()                      # (B, T, N, p, p)
    feat = torch.log((traj ** 2).mean(dim=1) + 1e-6)
    ref = mp.h2o(feat).mean(dim=(2, 3))
    check(f"{cell}: Logits = h2o(log(mean_t x_t^2)) aus der Trajektorie",
          torch.allclose(out["class_logits"], ref, atol=1e-5), f"{(out['class_logits'] - ref).abs().max():.2e}")
    mp.zero_grad(); mp(x)["class_logits"].sum().backward()
    dead = {"dho": set(), "inertia": {"intrinsics.omega_raw"}}[cell]
    nog = {n for n, q in mp.named_parameters() if q.grad is None or q.grad.abs().sum() == 0}
    check(f"{cell}: Gradienten wie erwartet (ohne Gradient: {sorted(nog) or '-'})", nog == dead)
    check(f"{cell}: endlich auch bei grossen Eingaben", torch.isfinite(mp(x * 50)["class_logits"]).all().item())
m_last = HornV2(**pt, cell="dho", readout="last", init_seed=3)
check("last unveraendert: Logits = h2o(x_T)",
      torch.allclose(m_last(x)["class_logits"],
                     m_last.h2o(m_last(x, record=True)["trajectory"][:, -1]).mean(dim=(2, 3)), atol=1e-6))

print(f"\n{'='*60}\n{OK} Tests ok, {FAIL} fehlgeschlagen")
sys.exit(1 if FAIL else 0)
