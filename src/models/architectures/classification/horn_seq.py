"""HORN fuer Zeitreihen (EEG, EKG) -- die 1D-Entsprechung von Patch-HORN.

Warum ein eigenes Modul?
------------------------
``HornV2`` arbeitet auf Bildpatches mit Faltungen im Zustand.  Fuer Zeitreihen ist der
Zustand ein Vektor je Knoten, die Kopplung eine lineare Abbildung (wie im E24-Modell
``exp_synth_frequency.SeqModel``).  Die **Zellen und ihre Parametrisierung** werden
dagegen unveraendert aus :mod:`horn_v2` uebernommen -- ``dho``, ``inertia``, ``leaky``,
``residual`` sind also genau die Leiter aus dem BVM-Paper, stabil per Konstruktion.

    Signal (B, C, L)  ->  Zeitpatches (B, T, C*p)  ->  i2h  ->  Zelle x T  ->  Readout  ->  Kopf

Ein Integrationsschritt verarbeitet ``patch_len`` Abtastwerte, die Schrittrate ist also
``fs / patch_len``.  Welche Frequenzen die Oszillatoren darstellen koennen, haengt daran:
``omega`` (rad/Schritt) ist durch die Stabilitaetsgrenze auf ~1,95 beschraenkt, das
entspricht ``f_max ~ 0,31 * fs / patch_len``.  Bei 100 Hz und ``patch_len=10`` waeren
das nur ~3 Hz -- Alpha und Spindeln laegen ausserhalb.  :func:`omega_for_hz` rechnet ein
Frequenzband in die Initialisierung um.

Readouts: ``"last"`` (Endzustand, wie E24 und das Paper) oder ``"power"``
(``log`` der mittleren quadrierten Auslenkung ueber die Sequenz -- eine gelernte
Bandleistung, dimensionsgleich fuer alle Zellen).
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
from torch import Tensor, nn

from horn_v2 import _CELLS, Intrinsics

__all__ = ["HornSeq", "omega_for_hz", "max_hz"]


def omega_for_hz(f_hz: float, fs: float, patch_len: int, h: float = 1.0) -> float:
    """Kreisfrequenz je Integrationsschritt fuer eine Frequenz in Hz."""
    return 2.0 * math.pi * f_hz * patch_len / fs / h


def max_hz(fs: float, patch_len: int, gamma: float = 0.01, h: float = 1.0) -> float:
    """Hoechste darstellbare Frequenz (Stabilitaetsgrenze, implizite Daempfung)."""
    cap = math.sqrt(2.0 * (1.0 + math.exp(-2.0 * gamma * h))) / h * 0.98
    return cap * fs / (2.0 * math.pi * patch_len)


class HornSeq(nn.Module):
    """Oszillatornetz auf einer Zeitreihe; nur ``cell`` unterscheidet die Leiter."""

    def __init__(self, num_input: int = 1, num_output: int = 5, seq_len: int = 3000,
                 patch_len: int = 2, num_nodes: int = 128, *, cell: str = "dho",
                 readout: str = "last", intrinsics: str = "hetero_trainable",
                 param_mode: str = "bounded", damping: str = "implicit", h: float = 1.0,
                 omega: float = 0.224, gamma: float = 0.01, alpha: float = 0.04,
                 omega_min: float = 0.06,
                 omega_max: float = 1.9, gamma_std: float = 0.003, alpha_std: float = 0.01,
                 gain_rec: Optional[float] = None, init_seed: Optional[int] = None) -> None:
        super().__init__()
        if cell not in _CELLS:
            raise ValueError(f"unknown cell {cell!r}, expected one of {sorted(_CELLS)}")
        if readout not in ("last", "power"):
            raise ValueError(f"unknown readout {readout!r}")
        if seq_len % patch_len:
            raise ValueError(f"seq_len {seq_len} not divisible by patch_len {patch_len}")
        self.num_input, self.num_output, self.num_nodes = num_input, num_output, num_nodes
        self.seq_len, self.patch_len = seq_len, patch_len
        self.num_timesteps = seq_len // patch_len
        self.readout, self.h, self.cell_name = readout, h, cell

        gen = torch.Generator().manual_seed(init_seed) if init_seed is not None else None
        self.i2h = nn.Linear(num_input * patch_len, num_nodes)
        # kein Bias: er waere neben dem i2h-Bias redundant
        self.h2h = nn.Linear(num_nodes, num_nodes, bias=False)
        self.intrinsics = Intrinsics(
            num_nodes, mode=intrinsics, param_mode=param_mode, damping=damping, h=h,
            omega=omega, gamma=gamma, alpha=alpha, omega_min=omega_min, omega_max=omega_max,
            gamma_std=gamma_std, alpha_std=alpha_std, generator=gen)
        kw = dict(h=h)
        if cell in ("dho", "inertia"):
            kw["damping"] = damping
        self.cell = _CELLS[cell](self.intrinsics, **kw)
        self.register_buffer("gain", torch.tensor(float(
            gain_rec if gain_rec is not None else num_nodes ** -0.5)))
        self.head = nn.Linear(num_nodes, num_output)

    def _coefficients(self) -> Tuple[Optional[Tensor], ...]:
        """Zellkoeffizienten von (1, N, 1, 1) auf (1, N) -- der Zustand ist hier (B, N)."""
        return tuple(c.view(1, -1) if c is not None else None for c in self.cell.coefficients())

    def macs(self) -> Dict[str, int]:
        """Analytische Linear-MACs je Sequenz (ohne elementweise Zellarbeit)."""
        t, n = self.num_timesteps, self.num_nodes
        i2h = t * self.i2h.in_features * n
        h2h = t * n * n
        head = n * self.num_output
        return {"i2h": i2h, "h2h": h2h, "head": head, "total": i2h + h2h + head}

    @torch.no_grad()
    def diagnostics(self) -> Dict[str, float]:
        return self.intrinsics.diagnostics()

    def forward(self, x: Tensor) -> Tensor:              # x: (B, C, L)
        b, c, length = x.shape
        t_steps, p = length // self.patch_len, self.patch_len
        u = self.i2h(x.reshape(b, c, t_steps, p).permute(0, 2, 1, 3).reshape(b, t_steps, c * p))
        coeff = self._coefficients()
        state = tuple(torch.zeros(b, self.num_nodes, device=x.device, dtype=u.dtype)
                      for _ in range(self.cell.n_state))
        on = self.cell.couples_on
        power = None
        # unbind statt u[:, t]: der Backward von u[:, t] legt je Schritt einen Null-Tensor
        # der vollen Groesse (B, T, N) an -- O(T^2), bei T = 1500 der Engpass.
        for drive in u.unbind(1):
            coupled = self.gain * self.h2h(state[on])
            state = self.cell.step(state, drive, coupled, coeff)
            if self.readout == "power":
                sq = state[0] * state[0]
                power = sq if power is None else power + sq
        if self.readout == "power":
            feat = torch.log(power / t_steps + 1e-6)
        else:
            feat = self.cell.readout_var(state)
        return self.head(feat)
