"""Metrik klasifikasi, prediksi Dynamic, dan uji McNemar exact."""

from __future__ import annotations

from math import comb
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score


def classification_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, prob: np.ndarray
) -> dict[str, Any]:
    """Biner: ``prob`` = P(kelas 1) ``[n]`` atau ``[n, 2]``; F1/precision/recall kelas positif.

    Multikelas (``prob`` ``[n, C]``, C > 2): precision/recall/F1 macro dan ROC-AUC one-vs-rest
    macro (hanya bila semua C kelas muncul di ``y_true``).
    """
    prob = np.asarray(prob)
    multiclass = prob.ndim == 2 and prob.shape[1] > 2
    if prob.ndim == 2 and not multiclass:
        prob = prob[:, 1]
    avg = "macro" if multiclass else "binary"
    # Macro atas SEMUA kelas (termasuk yang absen di split ini), bukan hanya yang muncul.
    labels = list(range(prob.shape[1])) if multiclass else None
    kw = {"average": avg, "labels": labels, "zero_division": 0}
    metrics: dict[str, Any] = {
        "n": int(len(y_true)),
        "n_correct": int((y_true == y_pred).sum()),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, **kw)),
        "recall": float(recall_score(y_true, y_pred, **kw)),
        "f1": float(f1_score(y_true, y_pred, **kw)),
        "roc_auc": None,
        "average": "macro" if multiclass else "positive_class",
    }
    if multiclass:
        if len(np.unique(y_true)) == prob.shape[1]:
            metrics["roc_auc"] = float(
                roc_auc_score(y_true, prob, multi_class="ovr", average="macro")
            )
    elif len(np.unique(y_true)) == 2:
        metrics["roc_auc"] = float(roc_auc_score(y_true, prob))
    return metrics


def select_per_sample(values: np.ndarray, routes: np.ndarray) -> np.ndarray:
    """``values[routes[i], i]`` untuk ``values`` berbentuk ``[n_methods, n, ...]``."""
    return values[routes, np.arange(values.shape[1])]


def mcnemar_exact(correct_a: np.ndarray, correct_b: np.ndarray) -> dict[str, Any]:
    """Uji binomial exact dua sisi pada pasangan yang tidak sepakat (b: A benar & B salah)."""
    b = int((correct_a & ~correct_b).sum())
    c = int((~correct_a & correct_b).sum())
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "p_value": 1.0}
    tail = sum(comb(n, k) for k in range(min(b, c) + 1)) / 2**n
    return {"b": b, "c": c, "p_value": float(min(1.0, 2 * tail))}
