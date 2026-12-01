"""Konventionelle 1D-CNN als parametergleiche Baseline fuer die Zeitreihen-Experimente.

Bewusst gewoehnlich (wie ``tiny_cnn.TinyCNN`` fuer Bilder): ``stages`` Bloecke
Conv(k)-BN-ReLU-MaxPool mit konstanter Breite, Global Average Pooling, linearer Kopf.
Mit k=7 und Pool 4 ueber vier Stufen ist das rezeptive Feld 511 Abtastwerte
(~5 s bei 100 Hz).  Die Breite waehlt :func:`width_for_params` allein nach der
Parameterzahl des Vergleichsmodells.
"""
from __future__ import annotations

from typing import Dict

from torch import Tensor, nn

__all__ = ["CNN1D", "width_for_params"]


class CNN1D(nn.Module):
    def __init__(self, num_input: int = 1, num_output: int = 5, width: int = 32,
                 stages: int = 4, kernel_size: int = 7, pool: int = 4) -> None:
        super().__init__()
        layers, c = [], num_input
        for _ in range(stages):
            layers += [nn.Conv1d(c, width, kernel_size, padding=kernel_size // 2, bias=False),
                       nn.BatchNorm1d(width), nn.ReLU(), nn.MaxPool1d(pool, ceil_mode=True)]
            c = width
        self.features = nn.Sequential(*layers, nn.AdaptiveAvgPool1d(1))
        self.head = nn.Linear(width, num_output)
        self.width, self.stages, self.kernel_size, self.pool = width, stages, kernel_size, pool

    def macs(self, seq_len: int) -> Dict[str, int]:
        """Analytische Conv/Linear-MACs je Sequenz."""
        conv, length = 0, seq_len
        for m in self.features:
            if isinstance(m, nn.Conv1d):
                conv += m.in_channels * m.out_channels * m.kernel_size[0] * length
            elif isinstance(m, nn.MaxPool1d):
                length = -(-length // self.pool)
        head = self.head.in_features * self.head.out_features
        return {"conv": conv, "head": head, "total": conv + head}

    def forward(self, x: Tensor) -> Tensor:              # x: (B, C, L)
        return self.head(self.features(x).flatten(1))


def width_for_params(target: int, num_input: int, num_output: int, **kw) -> int:
    """Breite, deren Parameterzahl dem Ziel am naechsten kommt."""
    def count(w):
        return sum(p.numel() for p in CNN1D(num_input, num_output, w, **kw).parameters())
    return min(range(2, 513), key=lambda w: (abs(count(w) - target), w))
