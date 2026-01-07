"""Feature engineering for CTR prediction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from ctr_prediction.config import FeatureConfig


@dataclass
class FeatureArtifacts:
    """Artifacts generated during feature engineering."""

    global_ctr: float
    count_maps: Dict[str, pd.Series]
    user_sessions_map: pd.Series
    target_stats: Dict[str, pd.DataFrame]


class FeatureEngineer:
    """Create time, interaction, and aggregated features.

    This class computes leakage-aware aggregated CTR features by using
    out-of-fold statistics for the training data and full-train statistics
    for validation/test transforms.
    """

    def __init__(self, feature_config: FeatureConfig) -> None:
        self._config = feature_config
        self._artifacts: Optional[FeatureArtifacts] = None

    @property
    def artifacts(self) -> FeatureArtifacts:
        if self._artifacts is None:
            raise ValueError("FeatureEngineer must be fit before use.")
        return self._artifacts

    def fit(self, data: pd.DataFrame) -> "FeatureEngineer":
        """Fit aggregated statistics on training data.

        Args:
            data: Training dataframe containing the target column.

        Returns:
            The fitted FeatureEngineer.

        Raises:
            ValueError: If target column is missing.
        """
        target_col = self._config.target_col
        if target_col not in data.columns:
            raise ValueError("Training data must include target column.")

        global_ctr = float(data[target_col].mean())

        count_maps = {
            "user_id": data.groupby("user_id").size(),
            "product": data.groupby("product").size(),
            "campaign_id": data.groupby("campaign_id").size(),
        }
        user_sessions_map = (
            data.groupby("user_id")["session_id"].nunique()
        )

        target_stats = {
            "user_id": _compute_target_stats(
                data,
                group_col="user_id",
                target_col=target_col,
                global_ctr=global_ctr,
                smoothing=self._config.ctr_smoothing,
                clicks_col="user_total_clicks",
                ctr_col="user_ctr",
            ),
            "product": _compute_target_stats(
                data,
                group_col="product",
                target_col=target_col,
                global_ctr=global_ctr,
                smoothing=self._config.ctr_smoothing,
                clicks_col=None,
                ctr_col="product_ctr",
            ),
            "campaign_id": _compute_target_stats(
                data,
                group_col="campaign_id",
                target_col=target_col,
                global_ctr=global_ctr,
                smoothing=self._config.ctr_smoothing,
                clicks_col=None,
                ctr_col="campaign_ctr",
            ),
        }

        self._artifacts = FeatureArtifacts(
            global_ctr=global_ctr,
            count_maps=count_maps,
            user_sessions_map=user_sessions_map,
            target_stats=target_stats,
        )
        return self

    def fit_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Fit and transform training data with OOF target features.

        Args:
            data: Training dataframe containing the target column.

        Returns:
            Dataframe with engineered features.
        """
        self.fit(data)
        features = self.transform(data)
        oof_stats = self._oof_target_stats(data)
        for col in oof_stats.columns:
            features[col] = oof_stats[col]
        return features

    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Transform data using fitted statistics.

        Args:
            data: Dataframe to transform.

        Returns:
            Dataframe with engineered features.

        Raises:
            ValueError: If the engineer has not been fit.
        """
        _ = self.artifacts
        features = data.copy()

        features = _add_datetime_features(features, self._config.datetime_col)
        features = _add_interaction_features(features, self._config)

        features["user_total_views"] = (
            features["user_id"]
            .map(self.artifacts.count_maps["user_id"])
            .fillna(0)
        )
        features["product_views"] = (
            features["product"]
            .map(self.artifacts.count_maps["product"])
            .fillna(0)
        )
        features["campaign_views"] = (
            features["campaign_id"]
            .map(self.artifacts.count_maps["campaign_id"])
            .fillna(0)
        )
        features["user_sessions"] = (
            features["user_id"]
            .map(self.artifacts.user_sessions_map)
            .fillna(0)
        )

        features = _merge_target_stats(
            features,
            self.artifacts.target_stats["user_id"],
            "user_id",
            fill_clicks=True,
            global_ctr=self.artifacts.global_ctr,
        )
        features = _merge_target_stats(
            features,
            self.artifacts.target_stats["product"],
            "product",
            fill_clicks=False,
            global_ctr=self.artifacts.global_ctr,
        )
        features = _merge_target_stats(
            features,
            self.artifacts.target_stats["campaign_id"],
            "campaign_id",
            fill_clicks=False,
            global_ctr=self.artifacts.global_ctr,
        )

        return features

    def _oof_target_stats(self, data: pd.DataFrame) -> pd.DataFrame:
        """Compute out-of-fold aggregated target statistics.

        Args:
            data: Training dataframe containing the target column.

        Returns:
            Dataframe with OOF aggregated click and CTR features.
        """
        target = data[self._config.target_col]
        skf = StratifiedKFold(
            n_splits=self._config.oof_splits,
            shuffle=True,
            random_state=42,
        )

        oof = pd.DataFrame(index=data.index)
        group_cols = self._config.ctr_group_cols

        for train_idx, val_idx in skf.split(data, target):
            train_fold = data.iloc[train_idx]
            val_fold = data.iloc[val_idx]

            for group_col in group_cols:
                stats = _compute_target_stats(
                    train_fold,
                    group_col=group_col,
                    target_col=self._config.target_col,
                    global_ctr=self.artifacts.global_ctr,
                    smoothing=self._config.ctr_smoothing,
                    clicks_col=_clicks_name(group_col),
                    ctr_col=_ctr_name(group_col),
                )
                merged = val_fold[[group_col]].merge(
                    stats, on=group_col, how="left"
                )
                for col in stats.columns:
                    if col == group_col:
                        continue
                    fill_value = (
                        0.0 if col.endswith("clicks")
                        else self.artifacts.global_ctr
                    )
                    oof.loc[data.index[val_idx], col] = (
                        merged[col].fillna(fill_value).values
                    )

        return oof


def _add_datetime_features(
    data: pd.DataFrame, datetime_col: str
) -> pd.DataFrame:
    """Extract time-based features from timestamp column.

    Args:
        data: Input dataframe.
        datetime_col: Name of the timestamp column.

    Returns:
        Dataframe with derived time features.
    """
    data = data.copy()
    datetime = pd.to_datetime(data[datetime_col], errors="coerce")
    data["hour"] = datetime.dt.hour
    data["day_of_week"] = datetime.dt.dayofweek
    data["day_of_month"] = datetime.dt.day
    data["month"] = datetime.dt.month
    data["day_of_year"] = datetime.dt.dayofyear
    week_of_year = datetime.dt.isocalendar().week
    data["week_of_year"] = week_of_year.astype("Int64")
    data["is_weekend"] = data["day_of_week"].isin([5, 6]).astype(int)
    data["is_month_start"] = (
        datetime.dt.is_month_start.fillna(False).astype(int)
    )
    data["is_month_end"] = (
        datetime.dt.is_month_end.fillna(False).astype(int)
    )
    data["is_quarter_start"] = (
        datetime.dt.is_quarter_start.fillna(False).astype(int)
    )
    data["is_quarter_end"] = (
        datetime.dt.is_quarter_end.fillna(False).astype(int)
    )

    time_bins = [-1, 5, 11, 17, 23]
    time_labels = ["night", "morning", "afternoon", "evening"]
    data["time_of_day"] = pd.cut(
        data["hour"], bins=time_bins, labels=time_labels
    ).astype("string")

    return data


def _add_interaction_features(
    data: pd.DataFrame, config: FeatureConfig
) -> pd.DataFrame:
    """Create interaction features defined in the config.

    Args:
        data: Input dataframe.
        config: Feature engineering configuration.

    Returns:
        Dataframe with interaction features added.
    """
    data = data.copy()

    for left, right in config.interaction_pairs:
        feature_name = _interaction_name(left, right)
        left_val = data[left].astype("string").fillna("unknown")
        right_val = data[right].astype("string").fillna("unknown")
        data[feature_name] = left_val + "_" + right_val

    return data


def _compute_target_stats(
    data: pd.DataFrame,
    group_col: str,
    target_col: str,
    global_ctr: float,
    smoothing: float,
    clicks_col: Optional[str],
    ctr_col: str,
) -> pd.DataFrame:
    """Compute smoothed CTR statistics for a group.

    Args:
        data: Input dataframe.
        group_col: Column to group by.
        target_col: Target column name.
        global_ctr: Global CTR used for smoothing.
        smoothing: Smoothing factor.
        clicks_col: Optional name for clicks column.
        ctr_col: Name for CTR column.

    Returns:
        Dataframe with group-level CTR features.
    """
    grouped = data.groupby(group_col)[target_col].agg(["sum", "count"])
    grouped[ctr_col] = (
        grouped["sum"] + smoothing * global_ctr
    ) / (grouped["count"] + smoothing)

    stats = grouped.reset_index()[[group_col, ctr_col]]
    if clicks_col:
        stats[clicks_col] = grouped["sum"].values
    return stats


def _merge_target_stats(
    data: pd.DataFrame,
    stats: pd.DataFrame,
    group_col: str,
    fill_clicks: bool,
    global_ctr: float,
) -> pd.DataFrame:
    """Merge target statistics into a dataframe.

    Args:
        data: Input dataframe.
        stats: Group statistics dataframe.
        group_col: Join key column.
        fill_clicks: Whether to fill missing click counts with zero.
        global_ctr: Default CTR for unseen categories.

    Returns:
        Dataframe with target statistics merged.
    """
    data = data.merge(stats, on=group_col, how="left")
    for col in stats.columns:
        if col == group_col:
            continue
        if col.endswith("clicks") and fill_clicks:
            data[col] = data[col].fillna(0)
        elif col.endswith("ctr"):
            data[col] = data[col].fillna(global_ctr)
    return data


def _interaction_name(left: str, right: str) -> str:
    """Create a stable interaction feature name.

    Args:
        left: Left column name.
        right: Right column name.

    Returns:
        Interaction feature name.
    """
    return f"{left}_{right}_interaction"


def _ctr_name(group_col: str) -> str:
    """Map group column to CTR feature name.

    Args:
        group_col: Grouping column name.

    Returns:
        CTR feature name.
    """
    if group_col == "user_id":
        return "user_ctr"
    if group_col == "product":
        return "product_ctr"
    if group_col == "campaign_id":
        return "campaign_ctr"
    return f"{group_col}_ctr"


def _clicks_name(group_col: str) -> Optional[str]:
    """Map group column to clicks feature name.

    Args:
        group_col: Grouping column name.

    Returns:
        Clicks feature name or None for non-user groups.
    """
    if group_col == "user_id":
        return "user_total_clicks"
    return None
