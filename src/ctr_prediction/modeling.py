"""Model definitions and training helpers."""

from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import (
    compute_class_weight,
    compute_sample_weight,
)

try:
    from imblearn.ensemble import BalancedRandomForestClassifier
except ImportError:  # pragma: no cover - optional dependency
    BalancedRandomForestClassifier = None

try:
    from xgboost import XGBClassifier
except ImportError:  # pragma: no cover - optional dependency
    XGBClassifier = None

try:
    import lightgbm as lgb
except ImportError:  # pragma: no cover - optional dependency
    lgb = None


def build_models(
    y_train: np.ndarray,
    random_state: int,
    n_jobs: int,
) -> Dict[str, object]:
    """Create model suite.

    Args:
        y_train: Training target array.
        random_state: Random seed.
        n_jobs: Number of threads for parallel estimators.

    Returns:
        Dictionary of model name to estimator.
    """
    class_weight = _compute_class_weight(y_train)

    models: Dict[str, object] = {
        "logistic_regression": LogisticRegression(
            solver="saga",
            max_iter=500,
            class_weight=class_weight,
            n_jobs=n_jobs,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=n_jobs,
        ),
        "hist_gradient_boost": HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.05,
            max_depth=6,
            random_state=random_state,
        ),
    }

    if BalancedRandomForestClassifier is not None:
        models["balanced_random_forest"] = BalancedRandomForestClassifier(
            n_estimators=300,
            sampling_strategy="auto",
            random_state=random_state,
            n_jobs=n_jobs,
        )

    if XGBClassifier is not None:
        scale_pos_weight = _scale_pos_weight(y_train)
        models["xgboost"] = XGBClassifier(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="binary:logistic",
            eval_metric="auc",
            tree_method="hist",
            random_state=random_state,
            n_jobs=n_jobs,
            scale_pos_weight=scale_pos_weight,
        )

    if lgb is not None:
        models["lightgbm"] = lgb.LGBMClassifier(
            boosting_type="gbdt",
            objective="binary",
            metric="auc",
            n_estimators=500,
            learning_rate=0.05,
            num_leaves=63,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=random_state,
            n_jobs=n_jobs,
        )

    return models


def fit_models(
    models: Dict[str, object],
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> Dict[str, object]:
    """Fit all models with class-balanced sample weights.

    Args:
        models: Dictionary of model name to estimator.
        X_train: Training features.
        y_train: Training targets.

    Returns:
        Dictionary of model name to fitted estimator.
    """
    sample_weight = compute_sample_weight(class_weight="balanced", y=y_train)
    fitted: Dict[str, object] = {}
    for name, model in models.items():
        fitted[name] = _fit_with_optional_weights(
            model, X_train, y_train, sample_weight
        )
    return fitted


def _fit_with_optional_weights(
    model: object,
    X_train: np.ndarray,
    y_train: np.ndarray,
    sample_weight: np.ndarray,
) -> object:
    """Fit model with optional sample weights.

    Args:
        model: Estimator to fit.
        X_train: Training features.
        y_train: Training targets.
        sample_weight: Sample weights for imbalance handling.

    Returns:
        Fitted estimator.
    """
    try:
        model.fit(X_train, y_train, sample_weight=sample_weight)
        return model
    except TypeError:
        model.fit(X_train, y_train)
        return model


def _compute_class_weight(y_train: np.ndarray) -> dict:
    """Compute balanced class weights.

    Args:
        y_train: Training target array.

    Returns:
        Mapping of class label to weight.
    """
    classes = np.unique(y_train)
    weights = compute_class_weight(
        class_weight="balanced", classes=classes, y=y_train
    )
    return {cls: weight for cls, weight in zip(classes, weights)}


def _scale_pos_weight(y_train: np.ndarray) -> float:
    """Compute positive class scaling ratio for XGBoost.

    Args:
        y_train: Training target array.

    Returns:
        Ratio of negative to positive counts.
    """
    counts = np.bincount(y_train.astype(int))
    if len(counts) < 2 or counts[1] == 0:
        return 1.0
    return counts[0] / counts[1]
