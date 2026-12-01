"""Parameter-gematchte konventionelle CNN-Baseline.

Warum eine neue Baseline?
-------------------------
``small_cnn.SmallCNN`` ist trotz ihres Namens **keine** konventionelle CNN: sie
wendet denselben Conv-Block ``num_timesteps``-mal mit geteilten Gewichten und
Residual-Addition an, ohne Normalisierung und ohne Downsampling.  Damit ist sie
selbst schon eine rekurrente Architektur und als "klassische Baseline"
falsch etikettiert -- ein Vergleich gegen sie beantwortet nicht, wie sich HORN
gegen ein gewoehnliches CNN schlaegt.

``TinyCNN`` ist bewusst gewoehnlich: Conv-BN-ReLU-Bloecke mit Downsampling,
Global Average Pooling, linearer Klassifikator.  Die Breite laesst sich ueber
:func:`width_for_params` so waehlen, dass die Parameterzahl einem Zielwert
entspricht.
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
from torch import Tensor, nn

__all__ = ["TinyCNN", "width_for_params"]


class TinyCNN(nn.Module):
    """Konventionelles kleines CNN mit Downsampling und GAP-Readout.

    Args:
        width: Kanalzahl der ersten Stufe; jede weitere Stufe verdoppelt sie.
        stages: Anzahl der Stufen (jede Stufe halbiert die Aufloesung).
        blocks_per_stage: Conv-BN-ReLU-Bloecke pro Stufe.
        norm: Normalisierung nach jeder Faltung. Abschaltbar, um den Einfluss der
            Normalisierung auf das fruehe Lernen zu isolieren.
        norm_type: ``"batch"`` oder ``"group"``. Wichtig fuer Robustheitsvergleiche:
            BatchNorm kalibriert laufende Statistiken auf sauberen Daten und bricht
            unter Verteilungsverschiebung ein, GroupNorm normalisiert pro Sample und
            ist davon unabhaengig. HORN nutzt intern GroupNorm -- ein Robustheits-
            vergleich gegen eine BatchNorm-CNN waere also konfundiert.
        act: ``"relu"``, ``"tanh"`` oder ``"silu"``. Zweiter Robustheits-Confound:
            HORN verwendet eine BESCHRAENKTE Nichtlinearitaet (tanh), die grosse
            Stoerungen abschneidet; ReLU ist unbeschraenkt.
        downsample: MaxPool zwischen den Stufen. Abschaltbar, um eine Baseline
            **ohne Hierarchie** zu erzeugen -- so wie ``small_cnn.SmallCNN``.
    """

    def __init__(self, num_input: int = 3, num_output: int = 10, image_size: int = 32,
                 width: int = 20, stages: int = 3, blocks_per_stage: int = 1,
                 kernel_size: int = 3, norm: bool = True, downsample: bool = True,
                 norm_type: str = "batch", group_norm_groups: int = 4,
                 act: str = "relu") -> None:
        super().__init__()
        self.num_input, self.num_output, self.image_size = num_input, num_output, image_size
        self.width, self.stages, self.blocks_per_stage = width, stages, blocks_per_stage
        self.kernel_size = kernel_size
        pad = kernel_size // 2

        layers: list[nn.Module] = []
        c_in = num_input
        self._shapes = []          # (c_in, c_out, spatial) je Conv, fuer die MAC-Zaehlung
        res = image_size
        for s in range(stages):
            c_out = width * (2 ** s)
            for b in range(blocks_per_stage):
                layers.append(nn.Conv2d(c_in, c_out, kernel_size, padding=pad,
                                        bias=not norm))
                if norm:
                    if norm_type == "batch":
                        layers.append(nn.BatchNorm2d(c_out))
                    elif norm_type == "group":
                        gn = max(g for g in (group_norm_groups, 4, 2, 1) if c_out % g == 0)
                        layers.append(nn.GroupNorm(gn, c_out))
                    else:
                        raise ValueError(f"unknown norm_type {norm_type!r}")
                layers.append({"relu": nn.ReLU(inplace=True),
                               "tanh": nn.Tanh(),
                               "silu": nn.SiLU(inplace=True)}[act])
                self._shapes.append((c_in, c_out, res))
                c_in = c_out
            if s < stages - 1 and downsample:
                layers.append(nn.MaxPool2d(2))
                res //= 2
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(c_in, num_output)

    def macs(self) -> Dict[str, int]:
        conv = sum(ci * co * self.kernel_size ** 2 * r * r for ci, co, r in self._shapes)
        fc = self.fc.in_features * self.fc.out_features
        return {"conv": conv, "fc": fc, "total": conv + fc}

    def forward(self, x, record: bool = False) -> Dict[str, Tensor]:
        img = x["image"] if isinstance(x, dict) else x
        z = self.pool(self.features(img)).flatten(1)
        logits = self.fc(z)
        return {"class_logits": logits, "label_probs": torch.softmax(logits, dim=1)}


def width_for_params(target: int, *, num_input: int = 3, num_output: int = 10,
                     image_size: int = 32, stages: int = 3, blocks_per_stage: int = 1,
                     kernel_size: int = 3, lo: int = 2, hi: int = 512) -> int:
    """Kleinste Breite, deren Parameterzahl dem Ziel am naechsten kommt."""
    best, best_d = lo, None
    for w in range(lo, hi + 1):
        n = sum(p.numel() for p in TinyCNN(num_input=num_input, num_output=num_output,
                                           image_size=image_size, width=w, stages=stages,
                                           blocks_per_stage=blocks_per_stage,
                                           kernel_size=kernel_size).parameters())
        d = abs(n - target)
        if best_d is None or d < best_d:
            best, best_d = w, d
        if n > target * 2:
            break
    return best
