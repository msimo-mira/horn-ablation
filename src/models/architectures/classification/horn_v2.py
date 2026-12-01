"""HORN-CNN v2 -- a restructured, stability-safe reimplementation.

Motivation
----------
The original ``horn_cnn.HornCnn`` entangles four concerns in a single class with
24 constructor arguments: the oscillator dynamics, the spatial coupling operator,
the patch/input encoding, and the readout.  That makes controlled ablations hard
(the first-order control ends up changing five things at once) and it hides
several defects.  This module separates the four concerns:

    PatchSequence  ->  Coupling  ->  Cell  ->  Readout

Only the ``Cell`` differs between HORN and its mechanistic controls, so the
"does second-order dynamics help?" ablation is a one-argument change.

What is fixed relative to v1
---------------------------
* ``gain_rec_learnable`` is actually registered as a parameter.
* ``num_timesteps`` is never mutated in ``forward``; it is derived, not configured.
* ``AvgOverLastK`` normalises by the number of terms actually summed.
* Input dropout drops *channels*, not whole samples (v1 applied ``Dropout2d`` to a
  5-D tensor, which silently dropped entire (t, b) slices).
* ``GroupNorm`` group count is configurable instead of hard-wired to 8.
* ``shuffle`` actually does something, with three well-defined modes.
* Oscillator parameters are parameterised so that the discrete system is
  *provably* stable (see below).

Stability
---------
Linearising the cell without input gives a 2x2 update matrix.  For the explicit
damping used in v1,

    y <- (1 - 2*gamma*h) * y - h*omega^2 * x
    x <- x + h*y

the exact stability condition is ``0 < gamma*h < 1`` **and**
``h^2*omega^2 + 4*gamma*h < 4``.  v1 parameterises omega and gamma with
``softplus`` and therefore has no upper bound on either; trained models reach
``2*gamma*h = 1.8``, which flips the sign of the velocity update every step and
produces a period-2 artefact unrelated to omega.

This module defaults to *implicit* (exponential) damping,

    y <- exp(-2*gamma*h) * y - h*omega^2 * x
    x <- x + h*y

for which the condition collapses to ``h^2*omega^2 < 2*(1 + exp(-2*gamma*h))``
with **no upper bound on gamma at all**.  Both criteria were verified against the
spectral radius on 2e5 random (h, omega, gamma) triples.  With
``param_mode="bounded"`` omega is parameterised to satisfy the condition by
construction, so the model cannot leave the stable region during training.

Sequence length
---------------
In v1 the unroll length is pinned to the patch grid, ``T = (H/p) * (W/p)``.  A
node completes ``omega * T / (2*pi)`` oscillations during the unroll, so at
``patch_size=8`` on 32x32 (T=16) it cannot complete even one.  ``steps_per_patch``
decouples the two: the patch grid stays fixed and each patch is integrated for
``s`` steps, giving ``T = n_patches * s``.

With ``drive_mode="impulse"`` the input is injected only on the first sub-step of
each patch.  The drive is then an impulse train of period ``s``, whose harmonics
sit at multiples of ``1/s`` -- which is the classical setting in which a bank of
resonators performs a spectral decomposition.  ``drive_mode="hold"`` keeps the
patch drive constant across its sub-steps (zero-order hold) and integrates more
total forcing.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

__all__ = ["HornV2", "DHOCell", "LeakyCell", "ResidualCell", "InertiaCell"]

_SAFETY = 0.98  # keep strictly inside the stability boundary


# --------------------------------------------------------------------------- #
# Per-node intrinsic parameters
# --------------------------------------------------------------------------- #
class Intrinsics(nn.Module):
    """Per-node oscillator parameters with a stability-safe parameterisation.

    Args:
        num_nodes: number of oscillator channels.
        mode: ``"homogeneous"`` (one shared value, stored as a constant vector),
            ``"hetero_fixed"`` (heterogeneous but frozen) or
            ``"hetero_trainable"`` (heterogeneous and learned).
        param_mode: ``"bounded"`` guarantees discrete stability by construction;
            ``"softplus"`` reproduces the unbounded v1 behaviour for comparison.
        damping: ``"implicit"`` or ``"explicit"`` -- selects which stability
            bound is enforced.
        shuffle_omega: if True, the log-spaced omega values are randomly permuted
            across channels.  Without this, channel index correlates with
            frequency, and ``GroupNorm`` then normalises within narrow frequency
            bands (a coupling that is almost certainly unintended).
    """

    def __init__(self, num_nodes: int, *, mode: str = "hetero_trainable",
                 param_mode: str = "bounded", damping: str = "implicit",
                 h: float = 1.0, omega: float = 0.224, gamma: float = 0.01,
                 alpha: float = 0.04, omega_min: float = 0.08, omega_max: float = 0.35,
                 gamma_std: float = 0.003, alpha_std: float = 0.01,
                 shuffle_omega: bool = True, generator: Optional[torch.Generator] = None,
                 eps: float = 1e-4) -> None:
        super().__init__()
        if mode not in ("homogeneous", "hetero_fixed", "hetero_trainable"):
            raise ValueError(f"unknown intrinsics mode {mode!r}")
        if param_mode not in ("bounded", "softplus"):
            raise ValueError(f"unknown param_mode {param_mode!r}")
        if damping not in ("implicit", "explicit"):
            raise ValueError(f"unknown damping {damping!r}")
        self.num_nodes, self.mode = num_nodes, mode
        self.param_mode, self.damping, self.h, self.eps = param_mode, damping, h, eps

        n = num_nodes
        if mode == "homogeneous":
            om = torch.full((n,), float(omega))
            ga = torch.full((n,), float(gamma))
            al = torch.full((n,), float(alpha))
        else:
            om = torch.logspace(math.log10(omega_min), math.log10(omega_max), n)
            if shuffle_omega:
                om = om[torch.randperm(n, generator=generator)]
            ga = (torch.randn(n, generator=generator) * gamma_std + gamma).clamp(min=eps)
            al = (torch.randn(n, generator=generator) * alpha_std + alpha).clamp(min=eps)

        raw = self._to_raw(om, ga, al)
        names = ("omega_raw", "gamma_raw", "alpha_raw")
        for name, value in zip(names, raw):
            v = value.view(1, n, 1, 1)
            if mode == "hetero_trainable":
                self.register_parameter(name, nn.Parameter(v))
            else:
                self.register_buffer(name, v)

    # -- parameterisation ---------------------------------------------------- #
    def _omega_cap(self, gamma: Tensor) -> Tensor:
        """Largest omega that keeps the linearised cell inside the unit circle."""
        if self.damping == "implicit":
            cap2 = 2.0 * (1.0 + torch.exp(-2.0 * gamma * self.h))
        else:
            cap2 = torch.clamp(4.0 - 4.0 * gamma * self.h, min=1e-6)
        return torch.sqrt(cap2) / self.h

    def _to_raw(self, om: Tensor, ga: Tensor, al: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """Invert the forward parameterisation so that init values are reproduced."""
        inv_sp = lambda y: torch.log(torch.expm1(y.clamp(min=1e-8)))
        inv_sig = lambda u: torch.log(u.clamp(1e-6, 1 - 1e-6) / (1 - u.clamp(1e-6, 1 - 1e-6)))
        if self.param_mode == "softplus":
            return inv_sp(om), inv_sp(ga), inv_sp(al)
        if self.damping == "explicit":
            # gamma = (1/h) * sigmoid(raw) * SAFETY
            ga_raw = inv_sig(ga * self.h / _SAFETY)
        else:
            ga_raw = inv_sp(ga)  # unbounded above is safe with implicit damping
        cap = self._omega_cap(ga)
        return inv_sig(om / (cap * _SAFETY)), ga_raw, inv_sp(al)

    def forward(self) -> Tuple[Tensor, Tensor, Tensor]:
        """Return ``(alpha, omega, gamma)``, each shaped ``(1, N, 1, 1)``."""
        al = F.softplus(self.alpha_raw) + self.eps
        if self.param_mode == "softplus":
            return al, F.softplus(self.omega_raw) + self.eps, F.softplus(self.gamma_raw) + self.eps
        if self.damping == "explicit":
            ga = torch.sigmoid(self.gamma_raw) * _SAFETY / self.h
        else:
            ga = F.softplus(self.gamma_raw) + self.eps
        om = self._omega_cap(ga) * _SAFETY * torch.sigmoid(self.omega_raw)
        return al, om.clamp(min=self.eps), ga

    @torch.no_grad()
    def diagnostics(self) -> Dict[str, float]:
        """Damping ratio, oscillation budget and an exact stability check."""
        al, om, ga = self()
        om, ga, al = om.flatten(), ga.flatten(), al.flatten()
        zeta = ga / om
        if self.damping == "implicit":
            stable = (self.h ** 2 * om ** 2) < 2.0 * (1.0 + torch.exp(-2.0 * ga * self.h))
        else:
            stable = (ga * self.h > 0) & (ga * self.h < 1) & \
                     (self.h ** 2 * om ** 2 + 4 * ga * self.h < 4)
        return {
            "omega_median": om.median().item(), "omega_max": om.max().item(),
            "gamma_median": ga.median().item(), "gamma_max": ga.max().item(),
            "alpha_median": al.median().item(),
            "zeta_median": zeta.median().item(),
            "frac_overdamped": (zeta > 1).float().mean().item(),
            "frac_resonant": (zeta < 0.05).float().mean().item(),
            "frac_stable": stable.float().mean().item(),
        }


# --------------------------------------------------------------------------- #
# Cells -- the ONLY thing that differs between HORN and its controls
# --------------------------------------------------------------------------- #
class _Cell(nn.Module):
    n_state: int = 1
    couples_on: int = 0  # index into the state tuple fed to the coupling operator

    def init_state(self, b, n, hh, ww, device, dtype):
        z = torch.zeros(b, n, hh, ww, device=device, dtype=dtype)
        return tuple(z.clone() for _ in range(self.n_state))

    def readout_var(self, state):
        return state[0]


class DHOCell(_Cell):
    """Damped harmonic oscillator, symplectic Euler.  Second-order dynamics.

    ``y <- decay*y + h*(alpha*tanh(drive + gain*coupling(y)) - omega^2 * x)``
    ``x <- x + h*y``
    """

    n_state, couples_on = 2, 1  # couples on the velocity, as in the original HORN

    def __init__(self, intrinsics: Intrinsics, h: float = 1.0,
                 damping: str = "implicit", tanh_gain: float = 1.0) -> None:
        super().__init__()
        self.intr, self.h, self.damping, self.tanh_gain = intrinsics, h, damping, tanh_gain

    def coefficients(self):
        al, om, ga = self.intr()
        decay = torch.exp(-2.0 * ga * self.h) if self.damping == "implicit" \
            else (1.0 - 2.0 * ga * self.h)
        return al, om * om, decay

    def step(self, state, drive, coupled, coeff):
        al, om2, decay = coeff
        x, y = state
        y = decay * y + self.h * (al * torch.tanh((drive + coupled) * self.tanh_gain) - om2 * x)
        return (x + self.h * y, y)


class LeakyCell(_Cell):
    """First-order leaky integrator.  Same interface, no velocity, no restoring force.

    ``x <- (1 - h*lam)*x + h*alpha*tanh(drive + gain*coupling(x))``

    This is the mechanistic control for "does second-order dynamics help?".  Note
    that setting ``omega = 0`` in :class:`DHOCell` would *not* be a valid control,
    because the velocity variable -- and with it the second-order character --
    would survive.
    """

    n_state, couples_on = 1, 0

    def __init__(self, intrinsics: Intrinsics, h: float = 1.0, tanh_gain: float = 1.0) -> None:
        super().__init__()
        self.intr, self.h, self.tanh_gain = intrinsics, h, tanh_gain

    def coefficients(self):
        al, om, ga = self.intr()
        # reuse gamma as the leak rate; keep |1 - h*lam| < 1
        lam = torch.clamp(2.0 * ga, max=_SAFETY * 2.0 / self.h)
        return al, lam, None

    def step(self, state, drive, coupled, coeff):
        al, lam, _ = coeff
        (x,) = state
        return ((1.0 - self.h * lam) * x + self.h * al * torch.tanh((drive + coupled) * self.tanh_gain),)


class ResidualCell(_Cell):
    """Plain residual recurrence: no leak, no restoring force, no velocity.

    ``x <- x + h*alpha*tanh(drive + gain*coupling(x))``

    Isolates the contribution of recurrent weight sharing alone.
    """

    n_state, couples_on = 1, 0

    def __init__(self, intrinsics: Intrinsics, h: float = 1.0, tanh_gain: float = 1.0) -> None:
        super().__init__()
        self.intr, self.h, self.tanh_gain = intrinsics, h, tanh_gain

    def coefficients(self):
        al, _, _ = self.intr()
        return al, None, None

    def step(self, state, drive, coupled, coeff):
        al, _, _ = coeff
        (x,) = state
        return (x + self.h * al * torch.tanh((drive + coupled) * self.tanh_gain),)


class InertiaCell(_Cell):
    """Zwei Zustandsvariablen, aber KEINE Rueckstellkraft -- also omega = 0.

    ``y <- decay*y + h*alpha*tanh(drive + gain*coupling(y))``
    ``x <- x + h*y``

    Das ist die Kontrolle, die ``leaky`` nicht sein kann: sie hat dieselbe
    Geschwindigkeitsvariable und dieselbe Traegheit wie :class:`DHOCell`, aber der
    Term ``-omega^2 x`` fehlt, also gibt es keine Oszillation (die Eigenwerte sind
    reell). Damit trennt sich sauber:

        residual -> leaky : bringt ein Leck etwas?
        leaky    -> inertia: bringt eine ZWEITE Zustandsvariable etwas?
        inertia  -> dho    : bringt die OSZILLATION etwas?

    Erst der letzte Schritt isoliert die harmonische Dynamik.
    """

    n_state, couples_on = 2, 1

    def __init__(self, intrinsics: Intrinsics, h: float = 1.0,
                 damping: str = "implicit", tanh_gain: float = 1.0) -> None:
        super().__init__()
        self.intr, self.h, self.damping, self.tanh_gain = intrinsics, h, damping, tanh_gain

    def coefficients(self):
        al, om, ga = self.intr()
        decay = torch.exp(-2.0 * ga * self.h) if self.damping == "implicit"             else (1.0 - 2.0 * ga * self.h).clamp(min=-_SAFETY, max=1.0)
        return al, None, decay

    def step(self, state, drive, coupled, coeff):
        al, _, decay = coeff
        x, y = state
        y = decay * y + self.h * al * torch.tanh((drive + coupled) * self.tanh_gain)
        return (x + self.h * y, y)


_CELLS = {"dho": DHOCell, "leaky": LeakyCell, "residual": ResidualCell,
          "inertia": InertiaCell}


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class HornV2(nn.Module):
    """Patch-sequence oscillator network.

    Args:
        steps_per_patch: integration steps per patch.  ``T = n_patches * s``.
        drive_mode: ``"hold"`` repeats the patch drive on every sub-step,
            ``"impulse"`` applies it only on the first (an impulse train of
            period ``s``).
        cell: ``"dho"`` (second order), ``"leaky"`` (first order) or
            ``"residual"`` (no leak) -- the mechanistic ladder.
        readout: ``"last"``, ``"mean"``, ``"mean_last_k"``, ``"resonance"`` or
            ``"last_mean"``.  The latter is the dimension-matched control for
            ``"resonance"``: it also feeds ``2*num_nodes`` channels into ``h2o``
            (and therefore has the same parameter count) but carries no frequency
            selectivity whatsoever.  ``"power"`` (added 2026-10-01 for an exploratory
            test, POWER_PROTOKOLL.md) reads ``log(mean_t x_t^2 + 1e-6)`` per node and
            patch position -- a time-averaged energy, accumulated in float32, with the
            same channel count and parameters as ``"last"``.
        pos_embed: ``"none"``, ``"coord"`` (2 -> N linear map of the normalised
            patch coordinates, ``3*N`` parameters) or ``"learned"``
            (one bias vector per patch, ``n_patches*N`` parameters).
    """

    def __init__(self, num_input: int = 3, num_nodes: int = 32, num_output: int = 10,
                 image_size: int = 32, patch_size: int = 4, *,
                 steps_per_patch: int = 1, drive_mode: str = "hold",
                 cell: str = "dho",
                 num_conv_hidden_layers: int = 1, kernel_size: int = 3,
                 i2h_kernel_size: Optional[int] = None, h2o_kernel_size: Optional[int] = None,
                 group_norm_groups: int = 8,
                 intrinsics: str = "hetero_trainable", param_mode: str = "bounded",
                 damping: str = "implicit", shuffle_omega: bool = True,
                 h: float = 1.0, omega: float = 0.224, gamma: float = 0.01, alpha: float = 0.04,
                 omega_min: float = 0.08, omega_max: float = 0.35,
                 gamma_std: float = 0.003, alpha_std: float = 0.01,
                 gain_rec: Optional[float] = None, gain_rec_learnable: bool = False,
                 tanh_gain: float = 1.0,
                 readout: str = "last", readout_k: int = 16,
                 pos_embed: str = "none",
                 shuffle: str = "none", shuffle_seed: int = 0, scan: str = "raster",
                 input_dropout: float = 0.0, input_noise: float = 0.0,
                 input_norm: bool = False,
                 init_seed: Optional[int] = None) -> None:
        super().__init__()
        if image_size % patch_size:
            raise ValueError(f"image_size {image_size} not divisible by patch_size {patch_size}")
        if cell not in _CELLS:
            raise ValueError(f"unknown cell {cell!r}, expected one of {sorted(_CELLS)}")
        if drive_mode not in ("hold", "impulse"):
            raise ValueError(f"unknown drive_mode {drive_mode!r}")
        if readout not in ("last", "mean", "mean_last_k", "resonance", "last_mean", "power"):
            raise ValueError(f"unknown readout {readout!r}")
        if readout == "resonance" and cell != "dho":
            raise ValueError("readout='resonance' requires cell='dho'")
        if pos_embed not in ("none", "coord", "learned"):
            raise ValueError(f"unknown pos_embed {pos_embed!r}")
        if shuffle not in ("none", "fixed", "per_sample"):
            raise ValueError(f"unknown shuffle {shuffle!r}")
        if scan not in ("raster", "raster_transpose", "multiscale"):
            raise ValueError(f"unknown scan {scan!r}")
        if num_nodes % group_norm_groups:
            raise ValueError(f"num_nodes {num_nodes} not divisible by "
                             f"group_norm_groups {group_norm_groups}")

        self.num_input, self.num_nodes, self.num_output = num_input, num_nodes, num_output
        self.image_size, self.patch_size = image_size, patch_size
        self.grid = image_size // patch_size
        self.scan = scan
        base = self.grid * self.grid
        if scan == "raster_transpose":
            # jeder Ort wird zweimal besucht: einmal zeilenweise, einmal spaltenweise.
            # Ein Knoten sieht damit dieselbe Stelle in zwei verschiedenen Kontexten.
            self.n_patches = 2 * base
        elif scan == "multiscale":
            # erst eine grobe Fassung des ganzen Bildes (halbe Aufloesung, gleiche
            # Patchgroesse -> ein Viertel der Patches), dann die feinen Patches.
            # Gibt globalen Kontext, BEVOR die Details kommen.
            self.coarse_grid = max(1, self.grid // 2)
            self.n_patches = self.coarse_grid ** 2 + base
        else:
            self.n_patches = base
        self.steps_per_patch = int(steps_per_patch)
        self.num_timesteps = self.n_patches * self.steps_per_patch  # derived, never mutated
        self.drive_mode, self.readout, self.readout_k = drive_mode, readout, readout_k
        self.shuffle, self.input_noise = shuffle, input_noise
        self.h = h

        gen = torch.Generator().manual_seed(init_seed) if init_seed is not None else None

        ki = i2h_kernel_size or kernel_size
        ko = h2o_kernel_size or kernel_size
        self.i2h = nn.Conv2d(num_input, num_nodes, ki, padding=ki // 2)

        layers: list[nn.Module] = []
        for _ in range(num_conv_hidden_layers):
            layers += [nn.Conv2d(num_nodes, num_nodes, kernel_size, padding=kernel_size // 2,
                                 bias=False),  # bias is redundant in front of GroupNorm
                       nn.GroupNorm(group_norm_groups, num_nodes),
                       nn.SiLU()]
        self.coupling = nn.Sequential(*layers)

        self.intrinsics = Intrinsics(
            num_nodes, mode=intrinsics, param_mode=param_mode, damping=damping, h=h,
            omega=omega, gamma=gamma, alpha=alpha, omega_min=omega_min, omega_max=omega_max,
            gamma_std=gamma_std, alpha_std=alpha_std, shuffle_omega=shuffle_omega,
            generator=gen)
        cell_kwargs = dict(h=h, tanh_gain=tanh_gain)
        if cell == "dho":
            cell_kwargs["damping"] = damping
        self.cell = _CELLS[cell](self.intrinsics, **cell_kwargs)
        self.cell_name = cell

        g0 = gain_rec if gain_rec is not None else 1.0 / math.sqrt(num_nodes)
        if gain_rec_learnable:
            # inverse softplus so that softplus(raw) == g0 at initialisation
            self.gain_raw = nn.Parameter(torch.tensor(math.log(math.expm1(g0))))
        else:
            self.register_buffer("gain_const", torch.tensor(float(g0)))
        self.gain_rec_learnable = gain_rec_learnable

        read_ch = 2 * num_nodes if readout in ("resonance", "last_mean") else num_nodes
        self.h2o = nn.Conv2d(read_ch, num_output, ko, padding=ko // 2)

        self.pos_embed_mode = pos_embed
        if pos_embed == "coord":
            self.pos_proj = nn.Linear(2, num_nodes)
            g = self.grid
            base = torch.stack(torch.meshgrid(
                torch.linspace(-1, 1, g), torch.linspace(-1, 1, g),
                indexing="ij"), -1).reshape(g * g, 2)
            if scan == "raster":
                rc = base
            elif scan == "raster_transpose":
                idx = torch.arange(g * g).reshape(g, g).t().reshape(-1)
                rc = torch.cat([base, base[idx]], 0)
            else:                                    # multiscale
                cg = self.coarse_grid
                coarse = torch.stack(torch.meshgrid(
                    torch.linspace(-1, 1, cg), torch.linspace(-1, 1, cg),
                    indexing="ij"), -1).reshape(cg * cg, 2)
                rc = torch.cat([coarse, base], 0)
            assert rc.shape[0] == self.n_patches, (rc.shape, self.n_patches)
            self.register_buffer("patch_coords", rc)
        elif pos_embed == "learned":
            self.pos_table = nn.Parameter(torch.zeros(self.n_patches, num_nodes))

        if shuffle == "fixed":
            self.register_buffer(
                "perm", torch.randperm(self.n_patches,
                                       generator=torch.Generator().manual_seed(shuffle_seed)))
        self.drop_p = float(input_dropout)
        # Normalisierung der Eingangsprojektion. In v1 gibt es sie nirgends -- die
        # Baseline-Ablation zeigt, dass fehlende Normalisierung vor allem das FRUEHE
        # Lernen kostet, deshalb hier als schaltbare Option.
        self.input_norm = nn.GroupNorm(group_norm_groups, num_nodes) if input_norm else None

    # -- helpers ------------------------------------------------------------- #
    @property
    def gain(self) -> Tensor:
        return F.softplus(self.gain_raw) if self.gain_rec_learnable else self.gain_const

    def _split(self, batch: Tensor) -> Tensor:
        """(B, C, H, W) -> (n, B, C, p, p), zeilenweise ueber das Patchgitter."""
        p = self.patch_size
        b, c, hh, ww = batch.shape
        nh, nw = hh // p, ww // p
        x = batch.reshape(b, c, nh, p, nw, p).permute(0, 1, 2, 4, 3, 5)
        return x.reshape(b, c, nh * nw, p, p).permute(2, 0, 1, 3, 4)

    def to_patches(self, batch: Tensor) -> Tensor:
        """Patch-Sequenz gemaess ``scan``."""
        seq = self._split(batch)
        if self.scan == "raster":
            return seq
        if self.scan == "raster_transpose":
            g = self.grid
            idx = torch.arange(g * g, device=batch.device).reshape(g, g).t().reshape(-1)
            return torch.cat([seq, seq[idx]], dim=0)
        # multiscale: grobe Fassung voran
        coarse = F.avg_pool2d(batch, 2)
        cg = self.coarse_grid * self.patch_size
        if coarse.shape[-1] != cg:                      # auf ganzes Patchgitter bringen
            coarse = F.interpolate(coarse, size=(cg, cg), mode="bilinear",
                                   align_corners=False)
        return torch.cat([self._split(coarse), seq], dim=0)

    def macs(self) -> Dict[str, int]:
        """Analytic MAC count per block for one image.

        Reported per block on purpose: in v1 the entire apparent MAC advantage
        over a plain CNN came from ``h2o`` being evaluated on the patch-sized map
        rather than on the full image, which a single total hides.
        """
        p, n, t = self.patch_size, self.num_nodes, self.num_timesteps
        pos = p * p
        ki = self.i2h.kernel_size[0]
        ko = self.h2o.kernel_size[0]
        i2h = self.num_input * n * ki * ki * pos * self.n_patches
        conv = sum(m.in_channels * m.out_channels * m.kernel_size[0] * m.kernel_size[1]
                   for m in self.coupling if isinstance(m, nn.Conv2d))
        h2h = conv * pos * t
        h2o = self.h2o.in_channels * self.num_output * ko * ko * pos
        return {"i2h": i2h, "h2h": h2h, "h2o": h2o, "total": i2h + h2h + h2o}

    # -- forward ------------------------------------------------------------- #
    def forward(self, x, record: bool = False) -> Dict[str, Tensor]:
        img = x["image"] if isinstance(x, dict) else x
        patches = self.to_patches(img)                       # (P, B, C, p, p)
        p_cnt, b, c, ph, pw = patches.shape

        if self.shuffle == "fixed":
            patches = patches[self.perm]
        elif self.shuffle == "per_sample" and self.training:
            idx = torch.argsort(torch.rand(p_cnt, b, device=img.device), dim=0)
            patches = patches.gather(
                0, idx[:, :, None, None, None].expand(-1, -1, c, ph, pw))

        u = self.i2h(patches.reshape(p_cnt * b, c, ph, pw))
        u = u.reshape(p_cnt, b, self.num_nodes, ph, pw)

        if self.pos_embed_mode == "coord":
            u = u + self.pos_proj(self.patch_coords)[:, None, :, None, None]
        elif self.pos_embed_mode == "learned":
            u = u + self.pos_table[:, None, :, None, None]

        if self.input_norm is not None:
            u = self.input_norm(u.reshape(p_cnt * b, self.num_nodes, ph, pw)).reshape(
                p_cnt, b, self.num_nodes, ph, pw)
        if self.drop_p > 0 and self.training:
            # drop CHANNELS, jointly across the unroll; v1 dropped whole samples
            keep = (torch.rand(1, b, self.num_nodes, 1, 1, device=u.device) > self.drop_p)
            u = u * keep / (1.0 - self.drop_p)
        if self.input_noise > 0 and self.training:
            u = u + self.input_noise * torch.randn_like(u)

        coeff = self.cell.coefficients()
        state = self.cell.init_state(b, self.num_nodes, ph, pw, u.device, u.dtype)
        gain = self.gain
        s = self.steps_per_patch

        acc = None            # running sum for the mean readouts
        acc_n = 0
        cos_acc = sin_acc = None
        if self.readout == "resonance":
            _, om, _ = self.intrinsics()
            cos_acc = torch.zeros(b, self.num_nodes, ph, pw, device=u.device, dtype=u.dtype)
            sin_acc = torch.zeros_like(cos_acc)
        traj = [] if record else None

        keep_from = self.num_timesteps - min(self.readout_k, self.num_timesteps)
        t = 0
        for pi in range(p_cnt):
            for sub in range(s):
                drive = u[pi] if (self.drive_mode == "hold" or sub == 0) \
                    else torch.zeros_like(u[pi])
                coupled = gain * self.coupling(state[self.cell.couples_on])
                state = self.cell.step(state, drive, coupled, coeff)
                xt = self.cell.readout_var(state)
                if self.readout in ("mean", "last_mean"):
                    acc = xt if acc is None else acc + xt
                    acc_n += 1
                elif self.readout == "mean_last_k" and t >= keep_from:
                    acc = xt if acc is None else acc + xt
                    acc_n += 1
                elif self.readout == "resonance":
                    ang = om * t * self.h
                    cos_acc = cos_acc + xt * torch.cos(ang)
                    sin_acc = sin_acc + xt * torch.sin(ang)
                elif self.readout == "power":
                    sq = xt.float() * xt.float()
                    acc = sq if acc is None else acc + sq
                    acc_n += 1
                if record:
                    traj.append(xt)
                t += 1

        if self.readout == "last_mean":
            # Kontrolle zum Resonanz-Readout: gleiche Kanalzahl (2N) und damit gleiche
            # Parameterzahl, aber ohne jede Frequenzselektivitaet.
            feat = torch.cat([self.cell.readout_var(state), acc / acc_n], dim=1)
        elif self.readout in ("mean", "mean_last_k"):
            feat = acc / acc_n                       # normalised by terms ACTUALLY summed
        elif self.readout == "resonance":
            feat = torch.cat([cos_acc, sin_acc], dim=1) / self.num_timesteps
        elif self.readout == "power":
            feat = torch.log(acc / acc_n + 1e-6)     # zeitgemittelte Energie je Knoten und Ort
        else:
            feat = self.cell.readout_var(state)

        logits = self.h2o(feat).mean(dim=(2, 3))
        out = {"class_logits": logits, "label_probs": torch.softmax(logits, dim=1)}
        if record:
            out["trajectory"] = torch.stack(traj, 1)     # (B, T, N, p, p)
        return out
