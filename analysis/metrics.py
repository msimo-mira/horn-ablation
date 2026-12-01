"""Klassifikationsmetriken fuer die finale Experimentrunde (BVM 2027).

Warum eine eigene Datei?  Die Macro-AUROC in ``train.evaluate`` (bis 25.09.2026)
rechnete Raenge mit ``argsort(argsort(s))``.  Das vergibt bei gleichen Scores
willkuerliche, aufeinanderfolgende Raenge statt des Mittelrangs -- die Mann-Whitney-
Statistik ist dann nicht mehr die AUROC, sondern haengt von der Sortierreihenfolge ab.
Bei Softmax-Ausgaben in float32 sind Gleichstaende nicht selten (gesaettigte
Wahrscheinlichkeiten von exakt 1,0 oder 0,0).

Hier gilt:

* **Macro-AUROC** ist ``sklearn.metrics.roc_auc_score`` im One-vs-Rest-Modus, je
  Klasse binaer gerechnet und ungewichtet gemittelt.  Sind alle Klassen im Split
  vertreten, ist das Ergebnis identisch mit
  ``roc_auc_score(y, p, multi_class="ovr", average="macro")`` (getestet).
* **Fehlt eine Klasse** im Evaluationssplit, ist ihre One-vs-Rest-AUROC nicht
  definiert (sklearn wirft dann einen Fehler).  Gemittelt wird dann ueber die
  definierten Klassen; ``auroc_classes_defined`` haelt fest, ueber wie viele.
* **Balanced Accuracy** ist der Mittelwert der Recalls ueber die im Split
  vertretenen Klassen (wie sklearn, ohne dessen Warnung).
* **Macro-F1** ueber alle Klassen des Datensatzes, ``zero_division=0``.
* **NLL** ist die mittlere Kreuzentropie, aus den Logits in float64 gerechnet.

Alle Metriken werden aus den **vollstaendig gesammelten** Logits eines Splits
berechnet, nie als Mittel ueber Batches -- das Ergebnis haengt also nicht von der
Batchaufteilung ab.

``legacy_macro_auroc`` bildet die alte Rechnung nach, damit sich alte und neue
Zahlen vergleichen lassen.  Sie wird nur als Diagnose gespeichert.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np

try:  # auf dem Cluster und lokal vorhanden; im finalen Modus Pflicht
    import sklearn
    from sklearn.metrics import f1_score, roc_auc_score
    SKLEARN_VERSION: Optional[str] = sklearn.__version__
except ImportError:  # pragma: no cover
    SKLEARN_VERSION = None

__all__ = ["classification_metrics", "macro_auroc_ovr", "legacy_macro_auroc",
           "softmax_np", "SKLEARN_VERSION"]


def _require_sklearn():
    if SKLEARN_VERSION is None:
        raise RuntimeError("scikit-learn fehlt -- die finalen Metriken brauchen es")


def softmax_np(logits: np.ndarray) -> np.ndarray:
    z = logits.astype(np.float64)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def macro_auroc_ovr(y_true: np.ndarray, prob: np.ndarray, n_classes: Optional[int] = None):
    """Macro-AUROC (One-vs-Rest) mit korrekter Behandlung von Gleichstaenden.

    Rueckgabe ``(auroc, n_defined)``.  ``auroc`` ist ``nan``, wenn keine Klasse
    definiert ist (etwa ein Split mit nur einer Klasse).
    """
    _require_sklearn()
    y_true = np.asarray(y_true).astype(np.int64).ravel()
    prob = np.asarray(prob, dtype=np.float64)
    k = prob.shape[1] if n_classes is None else int(n_classes)
    vals = []
    for c in range(k):
        pos = y_true == c
        if pos.all() or not pos.any():
            continue                      # One-vs-Rest fuer diese Klasse nicht definiert
        vals.append(roc_auc_score(pos.astype(np.int64), prob[:, c]))
    return (float(np.mean(vals)) if vals else float("nan")), len(vals)


def legacy_macro_auroc(y_true: np.ndarray, prob: np.ndarray) -> float:
    """Nachbau der bis 25.09.2026 verwendeten Rechnung (``argsort(argsort)``, Ties falsch).

    Nur zum Vergleich mit Altresultaten -- nicht fuer neue Aussagen verwenden.
    """
    import torch
    y = torch.as_tensor(np.asarray(y_true).astype(np.int64))
    p = torch.as_tensor(np.asarray(prob, dtype=np.float32))
    out = []
    for c in range(p.shape[1]):
        s = p[:, c]; pos = (y == c)
        n_pos, n_neg = pos.sum().item(), (~pos).sum().item()
        if n_pos == 0 or n_neg == 0:
            continue
        r = torch.argsort(torch.argsort(s)).float() + 1
        out.append((r[pos].sum().item() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
    return float(np.mean(out)) if out else float("nan")


def classification_metrics(y_true: np.ndarray, logits: np.ndarray,
                           n_classes: int) -> Dict[str, float]:
    """Alle finalen Metriken eines Splits aus den gesammelten Logits."""
    _require_sklearn()
    y = np.asarray(y_true).astype(np.int64).ravel()
    logits = np.asarray(logits, dtype=np.float64)
    prob = softmax_np(logits)
    pred = prob.argmax(axis=1)

    auroc, n_def = macro_auroc_ovr(y, prob, n_classes)
    present = np.unique(y)
    recalls = [(pred[y == c] == c).mean() for c in present]
    lse = np.log(np.exp(logits - logits.max(1, keepdims=True)).sum(1)) + logits.max(1)
    nll = float(np.mean(lse - logits[np.arange(len(y)), y]))
    return dict(
        accuracy=float((pred == y).mean()),
        macro_auroc=auroc,
        macro_f1=float(f1_score(y, pred, labels=list(range(n_classes)), average="macro",
                                zero_division=0)),
        balanced_accuracy=float(np.mean(recalls)),
        nll=nll,
        n=int(len(y)),
        auroc_classes_defined=int(n_def),
        classes_present=int(len(present)),
    )
