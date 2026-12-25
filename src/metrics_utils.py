"""Shared evaluation helpers."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def safe_auc(y_true, scores, multi_class: bool = False):
    y_true = np.asarray(y_true)
    if scores is None:
        return None
    try:
        scores = np.asarray(scores, dtype=float)
        if multi_class:
            if scores.ndim == 1:
                return None
            # LinearSVC returns margins; convert to a probability simplex for OVR AUC.
            shifted = scores - scores.max(axis=1, keepdims=True)
            exp = np.exp(shifted)
            scores = exp / exp.sum(axis=1, keepdims=True)
            return float(roc_auc_score(y_true, scores, multi_class="ovr", average="macro"))
        if scores.ndim == 2 and scores.shape[1] == 2:
            scores = scores[:, 1]
        return float(roc_auc_score(y_true, scores))
    except ValueError:
        return None


def classification_metrics(y_true, y_pred, scores=None, average: str = "binary", labels=None):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    multi = average != "binary"
    result = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average=average, zero_division=0, labels=labels)),
        "recall": float(recall_score(y_true, y_pred, average=average, zero_division=0, labels=labels)),
        "f1": float(f1_score(y_true, y_pred, average=average, zero_division=0, labels=labels)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "roc_auc": safe_auc(y_true, scores, multi_class=multi),
        "support": int(len(y_true)),
    }
    if average == "binary":
        result["precision_macro"] = float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        )
        result["recall_macro"] = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
        result["f1_macro"] = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    return result


def decision_scores(model, X):
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        if proba.ndim == 2 and proba.shape[1] == 2:
            return proba[:, 1]
        return proba
    if hasattr(model, "decision_function"):
        scores = model.decision_function(X)
        return scores
    return None
