"""Evaluation helpers for CTR prediction."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.feature_selection import RFE
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)


def evaluate_model(
    model: object,
    X_val: np.ndarray,
    y_val: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute core metrics for imbalanced classification.

    Args:
        model: Fitted classifier.
        X_val: Validation features.
        y_val: Validation targets.
        threshold: Decision threshold for class labels.

    Returns:
        Dictionary with f1 and roc_auc.
    """
    y_prob = predict_proba_safe(model, X_val)
    y_pred = (y_prob >= threshold).astype(int)

    return {
        "f1": f1_score(y_val, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_val, y_prob),
    }


def evaluate_models(
    models: Dict[str, object],
    X_val: np.ndarray,
    y_val: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, Dict[str, float]]:
    """Evaluate multiple fitted models.

    Args:
        models: Dictionary of model name to estimator.
        X_val: Validation features.
        y_val: Validation targets.
        threshold: Decision threshold for class labels.

    Returns:
        Nested dictionary of metrics by model name.
    """
    results: Dict[str, Dict[str, float]] = {}
    for name, model in models.items():
        results[name] = evaluate_model(
            model, X_val, y_val, threshold=threshold
        )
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


def calibration_curve_data(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Compute calibration curve data.

    Args:
        y_true: True labels.
        y_prob: Predicted probabilities.
        n_bins: Number of calibration bins.

    Returns:
        DataFrame with prob_true and prob_pred columns.
    """
    prob_true, prob_pred = calibration_curve(
        y_true, y_prob, n_bins=n_bins, strategy="uniform"
    )
    return pd.DataFrame(
        {"prob_true": prob_true, "prob_pred": prob_pred}
    )




def cv_roc_auc_scores(
    model: object,
    X: np.ndarray,
    y: np.ndarray,
    cv,
) -> pd.DataFrame:
    """Compute train/validation ROC-AUC across CV folds.

    Args:
        model: Base estimator to clone per fold.
        X: Feature matrix.
        y: Target array.
        cv: Cross-validation splitter.

    Returns:
        DataFrame with fold, split, and roc_auc columns.
    """
    rows = []
    for fold, (train_idx, val_idx) in enumerate(cv.split(X, y), start=1):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        fitted = clone(model)
        fitted.fit(X_train, y_train)

        for split, X_split, y_split in (
            ("train", X_train, y_train),
            ("val", X_val, y_val),
        ):
            probs = predict_proba_safe(fitted, X_split)
            rows.append(
                {
                    "fold": fold,
                    "split": split,
                    "roc_auc": roc_auc_score(y_split, probs),
                }
            )
    return pd.DataFrame(rows)


def cv_residuals(
    model: object,
    X: np.ndarray,
    y: np.ndarray,
    cv,
) -> pd.DataFrame:
    """Collect validation residuals across CV folds.

    Residuals are defined as y_true - y_prob.

    Args:
        model: Base estimator to clone per fold.
        X: Feature matrix.
        y: Target array.
        cv: Cross-validation splitter.

    Returns:
        DataFrame with fold, residual, and y_prob columns.
    """
    rows = []
    for fold, (train_idx, val_idx) in enumerate(cv.split(X, y), start=1):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        fitted = clone(model)
        fitted.fit(X_train, y_train)

        probs = predict_proba_safe(fitted, X_val)
        residuals = y_val - probs
        for res, prob in zip(residuals, probs):
            rows.append(
                {
                    "fold": fold,
                    "residual": float(res),
                    "y_prob": float(prob),
                }
            )
    return pd.DataFrame(rows)


def rfe_cv_roc_auc(
    estimator: object,
    X: np.ndarray,
    y: np.ndarray,
    cv,
    n_features: int,
    step: float = 0.1,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate RFE feature selection with CV ROC-AUC and residuals.

    Args:
        estimator: Base estimator used for RFE and final fit per fold.
        X: Feature matrix.
        y: Target array.
        cv: Cross-validation splitter.
        n_features: Number of features to select.
        step: Fraction of features to remove per iteration.

    Returns:
        Tuple of (cv_scores_df, residuals_df).
    """
    cv_rows = []
    residual_rows = []
    for fold, (train_idx, val_idx) in enumerate(cv.split(X, y), start=1):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        selector = RFE(
            estimator=clone(estimator),
            n_features_to_select=n_features,
            step=step,
        )
        selector.fit(X_train, y_train)

        X_train_sel = selector.transform(X_train)
        X_val_sel = selector.transform(X_val)

        fitted = clone(estimator)
        fitted.fit(X_train_sel, y_train)

        for split, X_split, y_split in (
            ("train", X_train_sel, y_train),
            ("val", X_val_sel, y_val),
        ):
            probs = predict_proba_safe(fitted, X_split)
            cv_rows.append(
                {
                    "fold": fold,
                    "split": split,
                    "roc_auc": roc_auc_score(y_split, probs),
                }
            )

        probs_val = predict_proba_safe(fitted, X_val_sel)
        residuals = y_val - probs_val
        for res, prob in zip(residuals, probs_val):
            residual_rows.append(
                {
                    "fold": fold,
                    "residual": float(res),
                    "y_prob": float(prob),
                }
            )

    return pd.DataFrame(cv_rows), pd.DataFrame(residual_rows)
