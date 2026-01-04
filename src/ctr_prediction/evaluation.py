"""Evaluation helpers for CTR prediction."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def evaluate_model(
    model: object,
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> Dict[str, float]:
    """Compute standard metrics for imbalanced classification.

    Args:
        model: Fitted classifier.
        X_val: Validation features.
        y_val: Validation targets.

    Returns:
        Dictionary with accuracy, precision, recall, f1, and roc_auc.
    """
    y_prob = predict_proba_safe(model, X_val)
    y_pred = (y_prob >= 0.5).astype(int)

    metrics = {
        "accuracy": accuracy_score(y_val, y_pred),
        "precision": precision_score(y_val, y_pred, zero_division=0),
        "recall": recall_score(y_val, y_pred, zero_division=0),
        "f1": f1_score(y_val, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_val, y_prob),
    }
    return metrics


def evaluate_models(
    models: Dict[str, object],
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> Dict[str, Dict[str, float]]:
    """Evaluate multiple fitted models.

    Args:
        models: Dictionary of model name to estimator.
        X_val: Validation features.
        y_val: Validation targets.

    Returns:
        Nested dictionary of metrics by model name.
    """
    results: Dict[str, Dict[str, float]] = {}
    for name, model in models.items():
        results[name] = evaluate_model(model, X_val, y_val)
    return results


def confusion_matrix_data(
    model: object,
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> np.ndarray:
    """Compute confusion matrix for a fitted model.

    Args:
        model: Fitted classifier.
        X_val: Validation features.
        y_val: Validation targets.

    Returns:
        Confusion matrix array.
    """
    y_prob = predict_proba_safe(model, X_val)
    y_pred = (y_prob >= 0.5).astype(int)
    return confusion_matrix(y_val, y_pred)


def roc_curve_data(
    model: object,
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute ROC curve data for a fitted model.

    Args:
        model: Fitted classifier.
        X_val: Validation features.
        y_val: Validation targets.

    Returns:
        Tuple of (fpr, tpr, thresholds).
    """
    y_prob = predict_proba_safe(model, X_val)
    return roc_curve(y_val, y_prob)


def predict_proba_safe(model: object, X_val: np.ndarray) -> np.ndarray:
    """Predict probabilities with safe fallbacks.

    Args:
        model: Fitted classifier.
        X_val: Validation features.

    Returns:
        Probability scores for the positive class.
    """
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X_val)[:, 1]
    if hasattr(model, "decision_function"):
        scores = model.decision_function(X_val)
        return _sigmoid(scores)
    return model.predict(X_val)


def _sigmoid(scores: np.ndarray) -> np.ndarray:
    """Compute sigmoid transformation.

    Args:
        scores: Array of raw scores.

    Returns:
        Array of probabilities.
    """
    return 1 / (1 + np.exp(-scores))
