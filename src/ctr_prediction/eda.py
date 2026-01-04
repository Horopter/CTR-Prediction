"""Exploratory data analysis for CTR prediction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from ctr_prediction.config import FeatureConfig
from ctr_prediction.data import load_dataset


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed arguments namespace.
    """
    parser = argparse.ArgumentParser(description="Run CTR EDA")
    parser.add_argument("--train-path", required=True)
    parser.add_argument("--output-dir", default="reports")
    parser.add_argument("--plots-dir", default="plots")
    return parser.parse_args()


def main() -> None:
    """Entry point for EDA.

    Returns:
        None.
    """
    args = parse_args()
    output_dir = Path(args.output_dir)
    plots_dir = Path(args.plots_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    feature_config = FeatureConfig()
    data = load_dataset(args.train_path, feature_config)
    _save_basic_summary(data, feature_config, output_dir)

    time_features = _extract_time_features(data, feature_config.datetime_col)
    data = pd.concat([data, time_features], axis=1)

    _plot_target_distribution(data, feature_config.target_col,
                              plots_dir / "target_distribution.png")
    _plot_ctr_by_feature(data, "hour", feature_config.target_col,
                         plots_dir / "ctr_by_hour.png")
    _plot_ctr_by_feature(data, "day_of_week", feature_config.target_col,
                         plots_dir / "ctr_by_dayofweek.png")
    _plot_ctr_by_feature(data, "gender", feature_config.target_col,
                         plots_dir / "ctr_by_gender.png")
    _plot_ctr_by_feature(data, "age_level", feature_config.target_col,
                         plots_dir / "ctr_by_age.png")

    _save_top_entities(
        data,
        entity_col="campaign_id",
        target_col=feature_config.target_col,
        output_path=output_dir / "top_campaigns.csv",
    )
    _save_top_entities(
        data,
        entity_col="product",
        target_col=feature_config.target_col,
        output_path=output_dir / "top_products.csv",
    )
    _save_top_entities(
        data,
        entity_col="webpage_id",
        target_col=feature_config.target_col,
        output_path=output_dir / "top_webpages.csv",
    )


def _save_basic_summary(
    data: pd.DataFrame,
    feature_config: FeatureConfig,
    output_dir: Path,
) -> None:
    """Persist basic dataset summary to JSON.

    Args:
        data: Input dataframe.
        feature_config: Feature engineering configuration.
        output_dir: Output directory for reports.

    Returns:
        None.
    """
    summary = {
        "rows": int(data.shape[0]),
        "columns": int(data.shape[1]),
        "ctr": float(data[feature_config.target_col].mean()),
        "missing_values": data.isna().sum().to_dict(),
    }
    summary_path = output_dir / "eda_summary.json"
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)


def _extract_time_features(
    data: pd.DataFrame, datetime_col: str
) -> pd.DataFrame:
    """Extract time-based features for EDA.

    Args:
        data: Input dataframe.
        datetime_col: Timestamp column name.

    Returns:
        Dataframe with time-based columns.
    """
    datetime = pd.to_datetime(data[datetime_col], errors="coerce")
    return pd.DataFrame(
        {
            "hour": datetime.dt.hour,
            "day_of_week": datetime.dt.dayofweek,
        },
        index=data.index,
    )


def _plot_target_distribution(
    data: pd.DataFrame,
    target_col: str,
    output_path: Path,
) -> None:
    """Plot target distribution.

    Args:
        data: Input dataframe.
        target_col: Target column name.
        output_path: Path to save the plot.

    Returns:
        None.
    """
    plt.figure(figsize=(5, 4))
    sns.countplot(data=data, x=target_col)
    plt.title("Target Distribution")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def _plot_ctr_by_feature(
    data: pd.DataFrame,
    feature_col: str,
    target_col: str,
    output_path: Path,
) -> None:
    """Plot CTR by a categorical or discrete feature.

    Args:
        data: Input dataframe.
        feature_col: Feature column name.
        target_col: Target column name.
        output_path: Path to save the plot.

    Returns:
        None.
    """
    grouped = data.groupby(feature_col)[target_col].mean().reset_index()
    plt.figure(figsize=(8, 4))
    sns.barplot(data=grouped, x=feature_col, y=target_col)
    plt.title(f"CTR by {feature_col}")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def _save_top_entities(
    data: pd.DataFrame,
    entity_col: str,
    target_col: str,
    output_path: Path,
    top_n: int = 20,
) -> None:
    """Save top-performing entities by CTR.

    Args:
        data: Input dataframe.
        entity_col: Column to group by.
        target_col: Target column name.
        output_path: Output CSV path.
        top_n: Number of entities to export.

    Returns:
        None.
    """
    grouped = data.groupby(entity_col)[target_col].agg(["mean", "count"])
    grouped = grouped.rename(
        columns={"mean": "ctr", "count": "impressions"}
    )
    grouped.sort_values(by="ctr", ascending=False).head(top_n).to_csv(
        output_path
    )


if __name__ == "__main__":
    main()
