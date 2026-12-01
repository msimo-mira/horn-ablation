"""Diagnosetest: KANN die HORN-Maschinerie ueberhaupt frequenzselektiv arbeiten?

Auf Bildern nutzt HORN die gelernte Eigenfrequenz nachweislich nicht (drei Tests mit
Kontrollen, alle negativ). Dafuer gibt es zwei moegliche Gruende:

  (a) Die Architektur KANN es nicht -- zu wenige Schritte, zu starke Daempfung,
      ungeeigneter Readout.
  (b) Die Architektur KANN es, aber Bilder enthalten keine label-relevante
      Frequenzstruktur, also lernt das Netz, sie zu ignorieren.

Dieses Skript entscheidet die Frage mit einer synthetischen Aufgabe, bei der die
Frequenz DAS Label ist. Loest HORN sie, gilt (b) und es lohnt sich, dem Bild
Frequenzstruktur zu geben (Rotations-Scan, laengerer Unroll, kleines zeta).
Loest HORN sie nicht, gilt (a) und die Architektur selbst muesste erst repariert werden.

Die Aufgabe ist bewusst so gebaut, dass NUR die Frequenz diskriminiert:
Phase, Amplitude und Rauschen sind zufaellig und klassenunabhaengig.

Aufruf:  python analysis/exp_synth_frequency.py
"""
from __future__ import annotations

import json, math, sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from train import RESULTS, set_seed  # noqa: E402

_SAFETY = 0.98


# --------------------------------------------------------------------------- Daten
def make_data(n, T=64, n_classes=8, f_lo=0.02, f_hi=0.45, noise=0.5, seed=0):
    """Klasse k <=> Frequenzband k. Phase, Amplitude und Rauschen sind zufaellig."""
    g = np.random.default_rng(seed)
    y = g.integers(0, n_classes, n)
    edges = np.linspace(f_lo, f_hi, n_classes + 1)
    f = g.uniform(edges[y], edges[y + 1])                 # Frequenz im Band der Klasse
    phi = g.uniform(0, 2 * np.pi, n)
    amp = g.uniform(0.7, 1.3, n)                          # Amplitude traegt kein Label
    t = np.arange(T)[None, :]
    x = amp[:, None] * np.sin(2 * np.pi * f[:, None] * t + phi[:, None])
    x = x + noise * g.standard_normal((n, T))
    return (torch.tensor(x, dtype=torch.float32).unsqueeze(-1),   # (n, T, 1)
            torch.tensor(y, dtype=torch.long),
            torch.tensor(f, dtype=torch.float32), edges)


# --------------------------------------------------------------------------- Modelle
class SeqModel(nn.Module):
    """Minimales Sequenzmodell mit austauschbarer Zustandsgleichung.

    cell='dho'      zweite Ordnung mit Rueckstellkraft (= HORN)
    cell='inertia'  zweite Ordnung ohne Rueckstellkraft (omega = 0)
    cell='leaky'    erste Ordnung
    readout='last'  Endzustand      'resonance'  Goertzel auf die eigene Frequenz
    """

    def __init__(self, n_nodes=32, n_classes=8, cell="dho", readout="last",
                 h=1.0, omega_min=0.02, omega_max=0.45, gamma=0.005, alpha=0.3,
                 trainable=True, seed=0):
        super().__init__()
        self.cell, self.readout, self.h, self.n = cell, readout, h, n_nodes
        g = torch.Generator().manual_seed(seed)
        # omega im Frequenz-, nicht im Kreisfrequenzmass initialisieren:
        # f in [f_min, f_max] -> omega = 2*pi*f
        f = torch.logspace(math.log10(omega_min), math.log10(omega_max), n_nodes)
        om = 2 * math.pi * f[torch.randperm(n_nodes, generator=g)]
        ga = torch.full((n_nodes,), float(gamma))
        al = torch.full((n_nodes,), float(alpha))
        inv_sp = lambda y: torch.log(torch.expm1(y.clamp(min=1e-8)))
        inv_sig = lambda u: torch.log(u.clamp(1e-6, 1 - 1e-6) / (1 - u.clamp(1e-6, 1 - 1e-6)))
        cap = torch.sqrt(2.0 * (1.0 + torch.exp(-2.0 * ga * h))) / h
        raw = (inv_sig(om / (cap * _SAFETY)), inv_sp(ga), inv_sp(al))
        for name, v in zip(("omega_raw", "gamma_raw", "alpha_raw"), raw):
            if trainable:
                self.register_parameter(name, nn.Parameter(v.clone()))
            else:
                self.register_buffer(name, v.clone())
        self.i2h = nn.Linear(1, n_nodes)
        self.h2h = nn.Linear(n_nodes, n_nodes)
        self.gain = n_nodes ** -0.5
        self.head = nn.Linear(2 * n_nodes if readout == "resonance" else n_nodes, n_classes)

    def intrinsics(self):
        ga = F.softplus(self.gamma_raw) + 1e-4
        al = F.softplus(self.alpha_raw) + 1e-4
        cap = torch.sqrt(2.0 * (1.0 + torch.exp(-2.0 * ga * self.h))) / self.h
        om = (cap * _SAFETY * torch.sigmoid(self.omega_raw)).clamp(min=1e-4)
        return al, om, ga

    def forward(self, x: Tensor) -> Tensor:                # x: (B, T, 1)
        B, T, _ = x.shape
        al, om, ga = self.intrinsics()
        decay = torch.exp(-2.0 * ga * self.h)
        om2 = om * om
        u = self.i2h(x)                                    # (B, T, N)
        st = torch.zeros(B, self.n, device=x.device)
        vel = torch.zeros_like(st)
        cos_a = torch.zeros_like(st); sin_a = torch.zeros_like(st)
        for t in range(T):
            drive = al * torch.tanh(u[:, t] + self.gain * self.h2h(
                vel if self.cell in ("dho", "inertia") else st))
            if self.cell == "dho":
                vel = decay * vel + self.h * (drive - om2 * st)
                st = st + self.h * vel
            elif self.cell == "inertia":
                vel = decay * vel + self.h * drive
                st = st + self.h * vel
            else:                                          # leaky
                st = (1 - self.h * 2 * ga) * st + self.h * drive
            if self.readout == "resonance":
                ang = om * t * self.h
                cos_a = cos_a + st * torch.cos(ang)
                sin_a = sin_a + st * torch.sin(ang)
        feat = torch.cat([cos_a, sin_a], 1) / T if self.readout == "resonance" else st
        return self.head(feat)


class Conv1D(nn.Module):
    """Konventionelle 1D-CNN-Baseline."""

    def __init__(self, n_classes=8, width=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, width, 5, padding=2), nn.BatchNorm1d(width), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(width, 2 * width, 5, padding=2), nn.BatchNorm1d(2 * width), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(2 * width, 4 * width, 5, padding=2), nn.BatchNorm1d(4 * width), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1))
        self.fc = nn.Linear(4 * width, n_classes)

    def forward(self, x):
        return self.fc(self.net(x.transpose(1, 2)).flatten(1))


# --------------------------------------------------------------------------- Training
def run(model, data, device, epochs=30, lr=3e-3, bs=1024, seed=0):
    xtr, ytr, xte, yte = data
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    g = torch.Generator(device=device); g.manual_seed(seed)
    n = len(xtr)
    for _ in range(epochs):
        model.train()
        idx = torch.randperm(n, device=device, generator=g)
        for i in range(0, n, bs):
            b = idx[i:i + bs]
            loss = F.cross_entropy(model(xtr[b]), ytr[b])
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        sch.step()
    model.eval()
    with torch.no_grad():
        acc = (torch.cat([model(xte[i:i + 1024]).argmax(1)
                          for i in range(0, len(xte), 1024)]) == yte).float().mean().item()
    return acc, model


if __name__ == "__main__":
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    T, K = 64, 8
    xtr, ytr, ftr, edges = make_data(20000, T=T, n_classes=K, seed=0)
    xte, yte, fte, _ = make_data(4000, T=T, n_classes=K, seed=1)
    data = (xtr.to(dev), ytr.to(dev), xte.to(dev), yte.to(dev))
    print(f"Synthetische Frequenzaufgabe: {K} Klassen, T={T}, Zufallsniveau {1/K:.3f}")
    print(f"Frequenzbaender: " + " ".join(f"{e:.3f}" for e in edges))

    out = {}
    print(f"\n{'Modell':34} {'Params':>7} {'Acc':>16}")
    variants = [
        ("HORN (dho), Readout last", dict(cell="dho", readout="last")),
        ("HORN (dho), Readout resonance", dict(cell="dho", readout="resonance")),
        ("HORN (dho), omega FEST", dict(cell="dho", readout="resonance", trainable=False)),
        ("inertia (2. Ordn., ohne w^2x)", dict(cell="inertia", readout="last")),
        ("leaky (1. Ordnung)", dict(cell="leaky", readout="last")),
    ]
    for name, kw in variants:
        accs, models = [], []
        for s in (0, 1):
            set_seed(s)
            m = SeqModel(n_nodes=32, n_classes=K, seed=s, **kw)
            a, m = run(m, data, dev, seed=s)
            accs.append(a); models.append(m)
        p = sum(q.numel() for q in models[0].parameters())
        print(f"{name:34} {p:>7} {np.mean(accs):.4f} ± {np.std(accs):.4f}")
        out[name] = dict(acc=float(np.mean(accs)), sd=float(np.std(accs)), params=p)
        if kw.get("cell") == "dho" and kw.get("trainable", True):
            with torch.no_grad():
                _, om, ga = models[0].intrinsics()
            f = (om / (2 * math.pi)).cpu().numpy()
            out[name]["freqs"] = sorted(f.tolist())
            out[name]["zeta"] = float(np.median((ga / om).cpu().numpy()))

    for s in (0, 1):
        set_seed(s)
        a, m = run(Conv1D(n_classes=K), data, dev, seed=s)
        out.setdefault("Conv1D", {"accs": []})["accs"].append(a)
    cn = out["Conv1D"]["accs"]
    print(f"{'Conv1D (konventionelle Baseline)':34} "
          f"{sum(q.numel() for q in Conv1D(n_classes=K).parameters()):>7} "
          f"{np.mean(cn):.4f} ± {np.std(cn):.4f}")

    # Wandern die gelernten Frequenzen zu den Klassenbaendern?
    key = "HORN (dho), Readout resonance"
    if key in out and "freqs" in out[key]:
        f0 = np.array(sorted(2 * math.pi * np.logspace(math.log10(0.02), math.log10(0.45), 32)
                             / (2 * math.pi)))
        f1 = np.array(out[key]["freqs"])
        print(f"\n  gelernte Frequenzen (Median)  : {np.median(f1):.4f}"
              f"   bei Initialisierung {np.median(f0):.4f}")
        print(f"  Anteil im Aufgabenband [0,02 .. 0,45]: {((f1 > 0.02) & (f1 < 0.45)).mean():.1%}")
        print(f"  zeta (Median)                 : {out[key]['zeta']:.4f}"
              f"   (Resonator braucht <= 0,05)")
    (RESULTS / "synth_frequency.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("\n-> results/synth_frequency.json")
