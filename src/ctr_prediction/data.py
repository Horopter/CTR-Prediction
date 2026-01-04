"""Data loading utilities."""

from __future__ import annotations

from typing import Iterable

import pandas as pd

from ctr_prediction.config import FeatureConfig


def load_dataset(path: str, feature_config: FeatureConfig) -> pd.DataFrame:
    """Load the CTR dataset and normalize basic types.

    Args:
        path: Path to the CSV file.
        feature_config: Feature engineering configuration.

    Returns:
        Loaded dataset with parsed timestamps and normalized categoricals.

    Raises:
        FileNotFoundError: If the path does not exist.
        ValueError: If required columns are missing.
    """
    data = pd.read_csv(path)
    _validate_schema(data, feature_config)

    data[feature_config.datetime_col] = pd.to_datetime(
        data[feature_config.datetime_col], errors="coerce"
    )

    _normalize_categoricals(data, feature_config.base_categorical_cols)

    return data


def _validate_schema(
    data: pd.DataFrame, feature_config: FeatureConfig
) -> None:
    """Validate minimum schema requirements.

    Args:
        data: Loaded dataframe.
        feature_config: Feature engineering configuration.

    Raises:
        ValueError: If required columns are missing.
    """
    required = set(
        [
            "session_id",
            feature_config.datetime_col,
            "user_id",
            *feature_config.base_categorical_cols,
        ]
    )
    missing = required.difference(data.columns)
    if missing:
        missing_list = ", ".join(sorted(missing))
        raise ValueError(f"Missing required columns: {missing_list}")


def _normalize_categoricals(
    data: pd.DataFrame, categorical_cols: Iterable[str]
) -> None:
    """Cast categorical columns to string dtype.

    Args:
        data: Input dataframe (modified in place).
        categorical_cols: Column names to normalize.

    Returns:
        None.
    """
    for col in categorical_cols:
        if col in data.columns:
            data[col] = data[col].astype("string")
