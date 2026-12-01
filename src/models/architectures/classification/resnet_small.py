"""ResNet-18/20 fuer kleine Bilder (28x28, 32x32).

Die Torchvision-Variante beginnt mit 7x7-Stride-2 plus MaxPool und wirft damit bei
28x28 fast alle Ortsinformation weg. Diese Fassung folgt der ueblichen Anpassung
(und der des MedMNIST-Referenzcodes): 3x3-Stem mit Stride 1, kein MaxPool.

Wird gebraucht, weil die ResNet-18-Zahlen auf medmnist.com unter einem ANDEREN
Protokoll entstanden sind (100 Epochen, Adam 1e-3, Batch 128, eigene Augmentierung,
Einzellauf). Fuer einen kontrollierten Vergleich muss ResNet-18 unter unserem
Protokoll laufen.
"""
from __future__ import annotations

from typing import Dict, List

import torch
from torch import Tensor, nn

__all__ = ["ResNetSmall"]


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, c_in: int, c_out: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.short = nn.Sequential()
        if stride != 1 or c_in != c_out:
            self.short = nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride, bias=False),
                                       nn.BatchNorm2d(c_out))
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: Tensor) -> Tensor:
        y = self.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return self.relu(y + self.short(x))


class ResNetSmall(nn.Module):
    """``depth=18`` ergibt das ResNet-18 des MedMNIST-Benchmarks (Breiten 64/128/256/512).

    ``depth=20`` mit ``width=16`` ergibt das klassische CIFAR-ResNet-20.
    """

    def __init__(self, num_input: int = 3, num_output: int = 10, image_size: int = 28,
                 depth: int = 18, width: int = 64) -> None:
        super().__init__()
        if depth == 18:
            blocks, widths, strides = [2, 2, 2, 2], [width, 2 * width, 4 * width, 8 * width], [1, 2, 2, 2]
        elif depth == 20:
            n = 3
            blocks, widths, strides = [n, n, n], [width, 2 * width, 4 * width], [1, 2, 2]
        else:
            raise ValueError(f"depth {depth} nicht unterstuetzt (18 oder 20)")
        self.stem = nn.Sequential(nn.Conv2d(num_input, widths[0], 3, 1, 1, bias=False),
                                  nn.BatchNorm2d(widths[0]), nn.ReLU(inplace=True))
        layers: List[nn.Module] = []
        c_in, res = widths[0], image_size
        self._shapes = [(num_input, widths[0], res)]
        for n_blk, c_out, st in zip(blocks, widths, strides):
            for b in range(n_blk):
                s = st if b == 0 else 1
                layers.append(BasicBlock(c_in, c_out, s))
                r_out = res // s
                self._shapes += [(c_in, c_out, r_out), (c_out, c_out, r_out)]
                if s != 1 or c_in != c_out:
                    self._shapes.append((c_in, c_out, r_out))   # 1x1-Shortcut, k=1
                c_in, res = c_out, r_out
        self.blocks = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(c_in, num_output)

    def macs(self) -> Dict[str, int]:
        conv = sum(ci * co * 9 * r * r for ci, co, r in self._shapes)
        fc = self.fc.in_features * self.fc.out_features
        return {"conv": conv, "fc": fc, "total": conv + fc}

    def forward(self, x, record: bool = False) -> Dict[str, Tensor]:
        img = x["image"] if isinstance(x, dict) else x
        z = self.pool(self.blocks(self.stem(img))).flatten(1)
        logits = self.fc(z)
        return {"class_logits": logits, "label_probs": torch.softmax(logits, dim=1)}
