"""Project configuration."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass(frozen=True)
class FeatureConfig:
    """Configuration for feature engineering and preprocessing."""

    datetime_col: str = "DateTime"
    target_col: str = "is_click"
    drop_cols: List[str] = field(
        default_factory=lambda: ["DateTime", "session_id", "user_id"]
    )
    base_categorical_cols: List[str] = field(
        default_factory=lambda: [
            "product",
            "campaign_id",
            "webpage_id",
            "product_category_1",
            "product_category_2",
            "gender",
            "user_group_id",
            "var_1",
        ]
    )
    interaction_pairs: List[tuple[str, str]] = field(
        default_factory=lambda: [
            ("user_id", "product"),
            ("campaign_id", "webpage_id"),
            ("gender", "age_level"),
        ]
    )
    ctr_group_cols: List[str] = field(
        default_factory=lambda: ["user_id", "product", "campaign_id"]
    )
    ctr_smoothing: float = 20.0
    oof_splits: int = 5


@dataclass(frozen=True)
class TrainingConfig:
    """Configuration for model training and evaluation."""

    test_size: float = 0.2
    random_state: int = 42
    n_jobs: int = -1
    max_features_plot: int = 20
