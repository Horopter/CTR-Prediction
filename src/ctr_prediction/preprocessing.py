"""Preprocessing utilities for CTR prediction."""

from __future__ import annotations

from typing import Iterable, List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder, StandardScaler


def split_features_target(
    data: pd.DataFrame,
    target_col: str,
    drop_cols: Iterable[str],
    require_target: bool = True,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Split dataframe into features and target.

    Args:
        data: Input dataframe.
        target_col: Name of the target column.
        drop_cols: Columns to drop from the features.
        require_target: Whether to raise if target is missing.

    Returns:
        Features dataframe and target series.

    Raises:
        ValueError: If target column is missing and required.
    """
    if target_col in data.columns:
        y = data[target_col]
    elif require_target:
        raise ValueError(f"Missing required target column: {target_col}")
    else:
        y = pd.Series(dtype=float)
    X = data.drop(columns=[target_col, *drop_cols], errors="ignore").copy()

    string_cols = X.select_dtypes(include=["string"]).columns
    if len(string_cols) > 0:
        X[string_cols] = X[string_cols].astype("object")
        X[string_cols] = X[string_cols].where(
            X[string_cols].notna(), np.nan
        )

    numeric_cols = X.select_dtypes(include=["number"]).columns
    if len(numeric_cols) > 0:
        X[numeric_cols] = X[numeric_cols].astype("float64")
    return X, y


def build_preprocessor(
    data: pd.DataFrame, categorical_cols: Iterable[str]
) -> Tuple[ColumnTransformer, List[str], List[str]]:
    """Create preprocessing pipeline with imputers and encoders.

    Args:
        data: Features dataframe.
        categorical_cols: Iterable of categorical column names.

    Returns:
        ColumnTransformer, categorical column list, numeric column list.
    """
    categorical_cols = [col for col in categorical_cols if col in data.columns]
    numeric_cols = [
        col for col in data.columns if col not in set(categorical_cols)
    ]

    categorical_pipeline = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "encoder",
            OrdinalEncoder(
                handle_unknown="use_encoded_value", unknown_value=-1
            ),
        ),
    ]

    numeric_pipeline = [
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", _pipeline(categorical_pipeline), categorical_cols),
            ("numeric", _pipeline(numeric_pipeline), numeric_cols),
        ]
    )

    return preprocessor, categorical_cols, numeric_cols


def _pipeline(steps):
    """Create a scikit-learn Pipeline from steps.

    Args:
        steps: Sequence of (name, transformer) tuples.

    Returns:
        Pipeline instance.
    """
    from sklearn.pipeline import Pipeline

    return Pipeline(steps)
