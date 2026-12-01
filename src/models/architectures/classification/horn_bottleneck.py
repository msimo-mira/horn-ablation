"""DHO als Bottleneck-Block in einem konventionellen CNN.

Die bisherige HORN-CNN ersetzt das gesamte CNN durch eine Patch-Rekurrenz und
verliert damit die Aufloesungshierarchie.  Diese Variante dreht das um: ein
gewoehnlicher Conv-Stem mit Downsampling erzeugt eine Merkmalskarte, und *nur*
der tiefste, breiteste Block wird durch die Oszillatordynamik ersetzt.

    Bild -> [Conv-BN-ReLU + MaxPool] x stages  ->  Zelle x T  ->  GAP -> Linear
                      Stem (Hierarchie)          Bottleneck        Kopf

Warum das die interessantere Einbaustelle ist:

* Die raeumliche Hierarchie kommt vom Stem -- genau das, was der Patch-Sequenz fehlt.
* Der Bottleneck liegt bei der *kleinsten* Aufloesung, T Iterationen sind dort am
  billigsten (bei 8x8 ein Sechzehntel der Kosten von 32x32).
* Die wichtigste Ablation wird trivial und exakt parametergleich: dieselbe
  Umgebung, nur die Zustandsgleichung des Blocks wechselt.

Die vier Varianten bilden ein 2x2:

    cell=residual, T=1   ->  gewoehnlicher Residual-Block (konventionelles CNN)
    cell=residual, T>1   ->  derselbe Block gewichtsgeteilt T-mal (Tiefe ohne Parameter)
    cell=leaky,    T>1   ->  Dynamik erster Ordnung
    cell=dho,      T>1   ->  Dynamik zweiter Ordnung

Alle vier haben identische Parameterzahl; nur die MACs skalieren mit T.
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
from torch import Tensor, nn

from horn_v2 import _CELLS, Intrinsics

__all__ = ["HornBottleneck", "HornMultiStage"]


def _make_coupling(kind: str, c: int, k: int, pad: int, groups: int) -> nn.Module:
    """Kopplungsoperator im Zeitschritt.

    Die Faltung *innerhalb* der Schleife dominiert den Rechenaufwand (85 % bei T=8).
    Diese Varianten bilden das Spektrum von "volle raeumliche Mischung" bis
    "gar keine Mischung, nur die DHO-Gleichung":

        conv3x3   -- 9*C^2 MACs je Position   (bisheriger Stand)
        conv1x1   -- C^2                      (nur Kanalmischung, 9x billiger)
        separable -- 9*C + C^2                (depthwise raeumlich + pointwise)
        none      -- 0                        (unabhaengige Oszillatoren je Kanal
                                               und Position, nur elementweise Ops)
    """
    if kind == "none":
        return nn.Identity()
    if kind == "conv3x3":
        body = [nn.Conv2d(c, c, k, padding=pad, bias=False)]
    elif kind == "conv1x1":
        body = [nn.Conv2d(c, c, 1, bias=False)]
    elif kind == "separable":
        body = [nn.Conv2d(c, c, k, padding=pad, groups=c, bias=False),
                nn.Conv2d(c, c, 1, bias=False)]
    else:
        raise ValueError(f"unknown coupling {kind!r}")
    return nn.Sequential(*body, nn.GroupNorm(groups, c), nn.SiLU())


class HornBottleneck(nn.Module):
    """Conv-Stem mit Downsampling, Oszillator-Bottleneck, GAP-Kopf.

    Args:
        width: Kanalzahl der ersten Stemstufe; jede weitere Stufe verdoppelt sie.
        stages: Stemstufen (jede halbiert die Aufloesung nach der ersten).
        steps: Iterationen des Bottleneck-Blocks (``T``).
        cell: ``"dho"``, ``"leaky"`` oder ``"residual"``.
        drive: ``"hold"`` speist die Stem-Merkmale in jedem Schritt ein
            (konstantes Forcing), ``"impulse"`` nur im ersten.
    """

    def __init__(self, num_input: int = 3, num_output: int = 10, image_size: int = 32, *,
                 width: int = 12, stages: int = 3, steps: int = 8, cell: str = "dho",
                 drive: str = "hold", kernel_size: int = 3, group_norm_groups: int = 8,
                 intrinsics: str = "hetero_trainable", param_mode: str = "bounded",
                 damping: str = "implicit", h: float = 1.0, omega: float = 0.224,
                 gamma: float = 0.01, alpha: float = 0.04, omega_min: float = 0.08,
                 omega_max: float = 0.35, gain_rec: Optional[float] = None,
                 coupling: str = "conv3x3", coupling_every: int = 1,
                 init_seed: Optional[int] = None) -> None:
        super().__init__()
        if cell not in _CELLS:
            raise ValueError(f"unknown cell {cell!r}")
        if drive not in ("hold", "impulse"):
            raise ValueError(f"unknown drive {drive!r}")
        self.steps, self.cell_name, self.drive = int(steps), cell, drive
        # Der Zustand wird in JEDEM Schritt integriert (elementweise, praktisch gratis),
        # der Kopplungsoperator aber nur jeden coupling_every-ten Schritt. Damit laesst
        # sich der Unroll verlaengern, ohne die MACs proportional zu erhoehen: zwischen
        # zwei Kopplungen schwingen die Oszillatoren frei.
        self.coupling_every = max(1, int(coupling_every))
        self.kernel_size = kernel_size
        pad = kernel_size // 2
        gen = torch.Generator().manual_seed(init_seed) if init_seed is not None else None

        layers, c_in, res = [], num_input, image_size
        self._stem_shapes = []
        for s in range(stages):
            c_out = width * (2 ** s)
            layers += [nn.Conv2d(c_in, c_out, kernel_size, padding=pad, bias=False),
                       nn.BatchNorm2d(c_out), nn.ReLU(inplace=True)]
            self._stem_shapes.append((c_in, c_out, res))
            c_in = c_out
            if s < stages - 1:
                layers.append(nn.MaxPool2d(2))
                res //= 2
        self.stem = nn.Sequential(*layers)
        self.c_bottleneck, self.res_bottleneck = c_in, res

        if c_in % group_norm_groups:
            group_norm_groups = max(g for g in (8, 4, 2, 1) if c_in % g == 0)
        self.coupling_type = coupling
        self.coupling = _make_coupling(coupling, c_in, kernel_size, pad, group_norm_groups)

        self.intrinsics = Intrinsics(c_in, mode=intrinsics, param_mode=param_mode,
                                     damping=damping, h=h, omega=omega, gamma=gamma,
                                     alpha=alpha, omega_min=omega_min, omega_max=omega_max,
                                     generator=gen)
        kw = dict(h=h)
        if cell == "dho":
            kw["damping"] = damping
        self.cell = _CELLS[cell](self.intrinsics, **kw)
        g0 = gain_rec if gain_rec is not None else c_in ** -0.5
        self.register_buffer("gain", torch.tensor(float(g0)))
        self.fc = nn.Linear(c_in, num_output)

    def macs(self) -> Dict[str, int]:
        stem = sum(ci * co * self.kernel_size ** 2 * r * r for ci, co, r in self._stem_shapes)
        c, r = self.c_bottleneck, self.res_bottleneck
        per_pos = {"conv3x3": c * c * self.kernel_size ** 2,
                   "conv1x1": c * c,
                   "separable": c * self.kernel_size ** 2 + c * c,
                   "none": 0}[self.coupling_type]
        n_coupled = (self.steps + self.coupling_every - 1) // self.coupling_every
        block = per_pos * r * r * n_coupled
        fc = self.fc.in_features * self.fc.out_features
        return {"stem": stem, "bottleneck": block, "fc": fc, "total": stem + block + fc}

    def forward(self, x, record: bool = False) -> Dict[str, Tensor]:
        img = x["image"] if isinstance(x, dict) else x
        u = self.stem(img)
        coeff = self.cell.coefficients()
        state = self.cell.init_state(*u.shape[:2], u.shape[2], u.shape[3], u.device, u.dtype)
        traj = [] if record else None
        zero = None
        for t in range(self.steps):
            drive = u if (self.drive == "hold" or t == 0) else torch.zeros_like(u)
            if t % self.coupling_every == 0:
                src = (self.cell.readout_var(state) if self.cell.couples_on == 0
                       else state[self.cell.couples_on])
                coupled = self.gain * self.coupling(src)
            else:
                if zero is None:
                    zero = torch.zeros_like(u)
                coupled = zero          # freies Schwingen zwischen den Kopplungen
            state = self.cell.step(state, drive, coupled, coeff)
            if record:
                traj.append(self.cell.readout_var(state))
        feat = self.cell.readout_var(state).mean(dim=(2, 3))
        logits = self.fc(feat)
        out = {"class_logits": logits, "label_probs": torch.softmax(logits, dim=1)}
        if record:
            out["trajectory"] = torch.stack(traj, 1)
        return out


class HornMultiStage(nn.Module):
    """Oszillator-Iterationen ueber MEHRERE Aufloesungsstufen verteilt.

    ``HornBottleneck`` fuehrt alle T Schritte am tiefsten Punkt aus.  Diese Variante
    verteilt sie: jede Stufe bekommt ihren eigenen Oszillatorblock mit eigenem
    Zustand, eigenen Intrinsics und eigener Schrittzahl ``stage_steps[s]``.

    Zur Machbarkeit bei unterschiedlichen Eingangsgroessen: das ist kein Problem.
    Der Zustand wird **nicht** ueber die Stufen getragen -- jede Stufe laeuft ihren
    eigenen kurzen Unroll und gibt nur die Merkmalskarte weiter, genau wie in einem
    ResNet jede Stufe ihre eigenen Bloecke hat.

    Und der Rechenaufwand ist dabei stufenunabhaengig: mit der ueblichen Regel
    "Kanaele verdoppeln, Aufloesung halbieren" kostet eine Faltung auf jeder Stufe
    gleich viel --

        Stufe 0:  w Kanaele  auf 32x32  ->  w^2 * 9 * 1024
        Stufe 1: 2w Kanaele  auf 16x16  -> 4w^2 * 9 *  256   (identisch)
        Stufe 2: 4w Kanaele  auf  8x8   -> 16w^2 * 9 *  64   (identisch)

    Ein Schritt bei hoher Aufloesung kostet also genauso viel wie einer im
    Bottleneck.  Das Umverteilen von T ist MAC-neutral.
    """

    def __init__(self, num_input: int = 3, num_output: int = 10, image_size: int = 32, *,
                 width: int = 7, stages: int = 3, stage_steps=(2, 3, 3), cell: str = "dho",
                 drive: str = "hold", kernel_size: int = 3, group_norm_groups: int = 8,
                 intrinsics: str = "hetero_trainable", param_mode: str = "bounded",
                 damping: str = "implicit", h: float = 1.0, omega: float = 0.224,
                 gamma: float = 0.01, alpha: float = 0.04, omega_min: float = 0.08,
                 omega_max: float = 0.35, coupling: str = "conv3x3",
                 alloc_unused_stages: bool = False,
                 init_seed: Optional[int] = None) -> None:
        super().__init__()
        stage_steps = tuple(stage_steps)
        if len(stage_steps) != stages:
            raise ValueError(f"stage_steps braucht {stages} Eintraege, hat {len(stage_steps)}")
        if cell not in _CELLS:
            raise ValueError(f"unknown cell {cell!r}")
        self.stage_steps, self.cell_name, self.drive = stage_steps, cell, drive
        self.coupling_type = coupling
        self.kernel_size, self.stages = kernel_size, stages
        pad = kernel_size // 2
        gen = torch.Generator().manual_seed(init_seed) if init_seed is not None else None

        self.stem = nn.ModuleList()
        self.couplings = nn.ModuleList()
        self.cells = nn.ModuleList()
        self.gains = []
        self._shapes, self._block_shapes = [], []
        c_in, res = num_input, image_size
        for s in range(stages):
            c_out = width * (2 ** s)
            self.stem.append(nn.Sequential(
                nn.Conv2d(c_in, c_out, kernel_size, padding=pad, bias=False),
                nn.BatchNorm2d(c_out), nn.ReLU(inplace=True)))
            self._shapes.append((c_in, c_out, res))
            gn = group_norm_groups if c_out % group_norm_groups == 0 else \
                max(g for g in (8, 4, 2, 1) if c_out % g == 0)
            # Stufen ohne Oszillatorschritte brauchen weder Kopplung noch Intrinsics.
            # Frueher wurden sie trotzdem angelegt und nie aufgerufen: bei
            # stage_steps=(8,0,0) waren das 3.888 von 18.142 Parametern (21,4 %),
            # die nie einen Gradienten bekamen und jeden Vergleich "bei gleicher
            # Parameterzahl" zu Ungunsten dieser Architektur verzerrt haben (E29).
            # alloc_unused_stages=True stellt das alte Verhalten zum Vergleich her.
            if stage_steps[s] > 0 or alloc_unused_stages:
                self.couplings.append(_make_coupling(coupling, c_out, kernel_size, pad, gn))
                intr = Intrinsics(c_out, mode=intrinsics, param_mode=param_mode,
                                  damping=damping, h=h, omega=omega, gamma=gamma,
                                  alpha=alpha, omega_min=omega_min, omega_max=omega_max,
                                  generator=gen)
                kw = dict(h=h)
                if cell == "dho":
                    kw["damping"] = damping
                self.cells.append(_CELLS[cell](intr, **kw))
            else:
                self.couplings.append(nn.Identity())     # parameterlose Platzhalter,
                self.cells.append(nn.Identity())         # im forward nie erreicht
            self.register_buffer(f"gain{s}", torch.tensor(c_out ** -0.5))
            self._block_shapes.append((c_out, res))
            c_in = c_out
            if s < stages - 1:
                res //= 2
        self.pool = nn.MaxPool2d(2)
        self.fc = nn.Linear(c_in, num_output)

    def macs(self) -> Dict[str, int]:
        k2 = self.kernel_size ** 2
        stem = sum(ci * co * k2 * r * r for ci, co, r in self._shapes)
        per = {"conv3x3": lambda c: c * c * k2, "conv1x1": lambda c: c * c,
               "separable": lambda c: c * k2 + c * c, "none": lambda c: 0}[self.coupling_type]
        block = sum(per(c) * r * r * t
                    for (c, r), t in zip(self._block_shapes, self.stage_steps))
        fc = self.fc.in_features * self.fc.out_features
        return {"stem": stem, "blocks": block, "fc": fc, "total": stem + block + fc}

    def forward(self, x, record: bool = False) -> Dict[str, Tensor]:
        """``record=True`` liefert zusaetzlich die Trajektorie der Readout-Variable
        (fuer ``dho``/``inertia`` die Position x, sonst den einzigen Zustand):
        ``trajectories[s]`` hat die Form ``(B, T_s, C_s, H_s, W_s)`` fuer jede Stufe
        mit Schritten, ``trajectory`` ist die der ersten solchen Stufe.  Die Logits
        sind mit und ohne ``record`` identisch."""
        img = x["image"] if isinstance(x, dict) else x
        z = img
        trajs: Dict[int, Tensor] = {}
        for s in range(self.stages):
            u = self.stem[s](z)
            steps = self.stage_steps[s]
            if steps > 0:
                cell = self.cells[s]
                coeff = cell.coefficients()
                state = cell.init_state(*u.shape[:2], u.shape[2], u.shape[3], u.device, u.dtype)
                gain = getattr(self, f"gain{s}")
                traj = [] if record else None
                for t in range(steps):
                    drive = u if (self.drive == "hold" or t == 0) else torch.zeros_like(u)
                    src = state[cell.couples_on] if cell.couples_on else cell.readout_var(state)
                    state = cell.step(state, drive, gain * self.couplings[s](src), coeff)
                    if record:
                        traj.append(cell.readout_var(state))
                z = cell.readout_var(state)
                if record:
                    trajs[s] = torch.stack(traj, 1)
            else:
                z = u
            if s < self.stages - 1:
                z = self.pool(z)
        logits = self.fc(z.mean(dim=(2, 3)))
        out = {"class_logits": logits, "label_probs": torch.softmax(logits, dim=1)}
        if record:
            out["trajectories"] = trajs
            if trajs:
                out["trajectory"] = trajs[min(trajs)]
        return out
