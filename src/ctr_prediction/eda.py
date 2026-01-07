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

    _plot_target_distribution(
        data,
        feature_config.target_col,
        plots_dir / "target_distribution.png",
    )
    _plot_ctr_by_feature(
        data,
        "hour",
        feature_config.target_col,
        plots_dir / "ctr_by_hour.png",
    )
    _plot_ctr_by_feature(
        data,
        "day_of_week",
        feature_config.target_col,
        plots_dir / "ctr_by_dayofweek.png",
    )
    _plot_ctr_by_feature(
        data,
        "month",
        feature_config.target_col,
        plots_dir / "ctr_by_month.png",
    )
    _plot_ctr_by_feature(
        data,
        "gender",
        feature_config.target_col,
        plots_dir / "ctr_by_gender.png",
    )
    _plot_ctr_by_feature(
        data,
        "age_level",
        feature_config.target_col,
        plots_dir / "ctr_by_age.png",
    )
    _plot_ctr_by_weekday_name(
        data,
        feature_config.target_col,
        plots_dir / "ctr_by_weekday_name.png",
    )
    _plot_hourly_clicks(
        data,
        feature_config.datetime_col,
        feature_config.target_col,
        plots_dir / "clicks_hourly.png",
    )
    _plot_hourly_clicks_zoom(
        data,
        feature_config.datetime_col,
        feature_config.target_col,
        plots_dir / "clicks_hourly_zoom.png",
    )
    _plot_product_gender_ctr(
        data,
        feature_config.target_col,
        plots_dir / "ctr_by_product_gender.png",
    )
    _save_top_campaign_product_clicks(
        data,
        feature_config.target_col,
        output_dir / "top_campaign_product_clicks.csv",
    )
    _plot_top_campaign_clicks(
        data,
        feature_config.target_col,
        plots_dir / "clicks_by_campaign.png",
    )
    _plot_usergroup_gender_heatmap(
        data,
        feature_config.target_col,
        plots_dir / "ctr_by_usergroup_gender.png",
    )
    _plot_numeric_correlation(
        data,
        plots_dir / "numeric_corr.png",
    )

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
            "month": datetime.dt.month,
            "weekday_name": datetime.dt.day_name(),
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


def _plot_hourly_clicks(
    data: pd.DataFrame,
    datetime_col: str,
    target_col: str,
    output_path: Path,
) -> None:
    """Plot hourly click counts over time.

    Args:
        data: Input dataframe.
        datetime_col: Timestamp column.
        target_col: Target column name.
        output_path: Path to save the plot.

    Returns:
        None.
    """
    time_indexed = data.set_index(datetime_col).sort_index()
    hourly_clicks = time_indexed[target_col].resample("H").sum()
    plt.figure(figsize=(10, 4))
    plt.plot(hourly_clicks.index, hourly_clicks.values)
    plt.title("Hourly Clicks Over Time")
    plt.xlabel("Time")
    plt.ylabel("Clicks")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def _plot_hourly_clicks_zoom(
    data: pd.DataFrame,
    datetime_col: str,
    target_col: str,
    output_path: Path,
) -> None:
    """Plot a two-day zoom of hourly clicks.

    Args:
        data: Input dataframe.
        datetime_col: Timestamp column.
        target_col: Target column name.
        output_path: Path to save the plot.

    Returns:
        None.
    """
    time_indexed = data.set_index(datetime_col).sort_index()
    hourly_clicks = time_indexed[target_col].resample("H").sum()
    if hourly_clicks.empty:
        return
    start = hourly_clicks.index.min()
    end = start + pd.Timedelta(days=2)
    zoom = hourly_clicks.loc[start:end]
    plt.figure(figsize=(10, 4))
    plt.plot(zoom.index, zoom.values)
    plt.title("Hourly Clicks (Two-Day Window)")
    plt.xlabel("Time")
    plt.ylabel("Clicks")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def _plot_ctr_by_weekday_name(
    data: pd.DataFrame,
    target_col: str,
    output_path: Path,
) -> None:
    """Plot CTR by weekday name.

    Args:
        data: Input dataframe.
        target_col: Target column name.
        output_path: Path to save the plot.

    Returns:
        None.
    """
    weekday_order = [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
    ]
    grouped = data.groupby("weekday_name")[target_col].mean()
    grouped = grouped.reindex(weekday_order).reset_index()
    plt.figure(figsize=(8, 4))
    sns.barplot(data=grouped, x="weekday_name", y=target_col)
    plt.title("CTR by Weekday")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def _plot_product_gender_ctr(
    data: pd.DataFrame,
    target_col: str,
    output_path: Path,
    top_n: int = 8,
) -> None:
    """Plot CTR by product and gender for top products.

    Args:
        data: Input dataframe.
        target_col: Target column name.
        output_path: Path to save the plot.
        top_n: Number of top products by volume to display.

    Returns:
        None.
    """
    top_products = data["product"].value_counts().head(top_n).index
    subset = data[data["product"].isin(top_products)]
    grouped = (
        subset.groupby(["product", "gender"])[target_col]
        .mean()
        .reset_index()
    )
    plt.figure(figsize=(10, 4))
    sns.barplot(data=grouped, x="product", y=target_col, hue="gender")
    plt.title("CTR by Product and Gender (Top Products)")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def _save_top_campaign_product_clicks(
    data: pd.DataFrame,
    target_col: str,
    output_path: Path,
    top_n: int = 15,
) -> None:
    """Save top campaign-product click totals.

    Args:
        data: Input dataframe.
        target_col: Target column name.
        output_path: Output CSV path.
        top_n: Number of rows to export.

    Returns:
        None.
    """
    grouped = (
        data.groupby(["campaign_id", "product"])[target_col]
        .sum()
        .reset_index()
        .rename(columns={target_col: "clicks"})
    )
    grouped.sort_values(by="clicks", ascending=False).head(top_n).to_csv(
        output_path, index=False
    )


def _plot_top_campaign_clicks(
    data: pd.DataFrame,
    target_col: str,
    output_path: Path,
    top_n: int = 10,
) -> None:
    """Plot top campaigns by click count.

    Args:
        data: Input dataframe.
        target_col: Target column name.
        output_path: Path to save the plot.
        top_n: Number of campaigns to display.

    Returns:
        None.
    """
    grouped = (
        data.groupby("campaign_id")[target_col]
        .sum()
        .sort_values(ascending=False)
        .head(top_n)
        .reset_index()
    )
    plt.figure(figsize=(8, 4))
    sns.barplot(data=grouped, x="campaign_id", y=target_col)
    plt.title("Top Campaigns by Clicks")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def _plot_usergroup_gender_heatmap(
    data: pd.DataFrame,
    target_col: str,
    output_path: Path,
) -> None:
    """Plot CTR heatmap by user group and gender.

    Args:
        data: Input dataframe.
        target_col: Target column name.
        output_path: Path to save the plot.

    Returns:
        None.
    """
    pivot = data.pivot_table(
        values=target_col,
        index="user_group_id",
        columns="gender",
        aggfunc="mean",
    )
    plt.figure(figsize=(8, 6))
    sns.heatmap(pivot, cmap="Blues")
    plt.title("CTR by User Group and Gender")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def _plot_numeric_correlation(
    data: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plot correlation heatmap for numeric features.

    Args:
        data: Input dataframe.
        output_path: Path to save the plot.

    Returns:
        None.
    """
    numeric_cols = data.select_dtypes(include=["number"]).columns
    drop_ids = [
        "session_id",
        "user_id",
        "campaign_id",
        "webpage_id",
    ]
    numeric_cols = [col for col in numeric_cols if col not in drop_ids]
    corr = data[numeric_cols].corr()
    plt.figure(figsize=(8, 6))
    sns.heatmap(corr, cmap="coolwarm", center=0)
    plt.title("Numeric Feature Correlation")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


if __name__ == "__main__":
    main()
