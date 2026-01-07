"""Visualization helpers for CTR prediction."""

from __future__ import annotations

from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def plot_model_comparison(
    metrics: pd.DataFrame, output_path: str
) -> None:
    """Plot grouped bar chart comparing model metrics.

    Args:
        metrics: DataFrame indexed by model name with metric columns.
        output_path: Path to save the plot.

    Returns:
        None.
    """
    melted = metrics.reset_index().melt(
        id_vars="index", var_name="metric", value_name="score"
    )
    plt.figure(figsize=(10, 6))
    sns.barplot(data=melted, x="metric", y="score", hue="index")
    plt.ylabel("Score")
    plt.xlabel("Metric")
    plt.title("Model Comparison")
    plt.legend(title="Model", bbox_to_anchor=(1.04, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_confusion_matrix(
    matrix: np.ndarray, output_path: str
) -> None:
    """Plot a confusion matrix heatmap.

    Args:
        matrix: Confusion matrix array.
        output_path: Path to save the plot.

    Returns:
        None.
    """
    plt.figure(figsize=(5, 4))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_roc_curve(
    fpr: np.ndarray, tpr: np.ndarray, output_path: str
) -> None:
    """Plot ROC curve.

    Args:
        fpr: False positive rate values.
        tpr: True positive rate values.
        output_path: Path to save the plot.

    Returns:
        None.
    """
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label="ROC")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_feature_importance(
    model: object,
    feature_names: Iterable[str],
    output_path: str,
    top_n: int = 20,
) -> None:
    """Plot top feature importances for a fitted model.

    Args:
        model: Fitted estimator.
        feature_names: Iterable of feature names.
        output_path: Path to save the plot.
        top_n: Number of top features to display.

    Returns:
        None.
    """
    importances = _extract_importances(model)
    if importances is None:
        return

    feature_names = list(feature_names)
    order = np.argsort(importances)[::-1][:top_n]
    data = pd.DataFrame(
        {
            "feature": [feature_names[i] for i in order],
            "importance": importances[order],
        }
    )

    plt.figure(figsize=(8, 6))
    sns.barplot(data=data, x="importance", y="feature", orient="h")
    plt.title("Top Feature Importances")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def _extract_importances(model: object) -> np.ndarray | None:
    """Extract feature importance values from a fitted model.

    Args:
        model: Fitted estimator.

    Returns:
        Array of importances or None if unavailable.
    """
    if hasattr(model, "feature_importances_"):
        return np.array(model.feature_importances_)
    if hasattr(model, "coef_"):
        coefs = np.array(model.coef_)
        return np.abs(coefs).ravel()
    return None


def plot_cv_roc_auc(
    cv_scores: pd.DataFrame,
    output_path: str,
) -> None:
    """Plot train/validation ROC-AUC across CV folds.

    Args:
        cv_scores: DataFrame with scenario, fold, split, roc_auc.
        output_path: Path to save the plot.

    Returns:
        None.
    """
    plt.figure(figsize=(8, 5))
    sns.lineplot(
        data=cv_scores,
        x="fold",
        y="roc_auc",
        hue="scenario",
        style="split",
        markers=True,
    )
    plt.title("Cross-Validation ROC-AUC")
    plt.xlabel("Fold")
    plt.ylabel("ROC-AUC")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_residuals(
    residuals: pd.DataFrame,
    output_path: str,
) -> None:
    """Plot residual distribution by scenario.

    Args:
        residuals: DataFrame with residual and scenario columns.
        output_path: Path to save the plot.

    Returns:
        None.
    """
    plt.figure(figsize=(8, 5))
    sns.histplot(
        data=residuals,
        x="residual",
        hue="scenario",
        bins=40,
        kde=True,
    )
    plt.title("Residual Distribution (y_true - y_prob)")
    plt.xlabel("Residual")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_calibration_curve(
    calibration_points: pd.DataFrame,
    output_path: str,
) -> None:
    """Plot calibration curves by scenario.

    Args:
        calibration_points: DataFrame with scenario, prob_pred, prob_true.
        output_path: Path to save the plot.

    Returns:
        None.
    """
    plt.figure(figsize=(7, 6))
    for scenario, subset in calibration_points.groupby("scenario"):
        plt.plot(
            subset["prob_pred"],
            subset["prob_true"],
            marker="o",
            label=scenario,
        )
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.title("Calibration Curve")
    plt.xlabel("Mean Predicted Probability")
    plt.ylabel("Observed Frequency")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
