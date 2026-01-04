"""Train and evaluate CTR models."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

from ctr_prediction.config import FeatureConfig, TrainingConfig
from ctr_prediction.data import load_dataset
from ctr_prediction.evaluation import (
    confusion_matrix_data,
    evaluate_models,
    roc_curve_data,
)
from ctr_prediction.features import FeatureEngineer
from ctr_prediction.modeling import build_models, fit_models
from ctr_prediction.preprocessing import (
    build_preprocessor,
    split_features_target,
)
from ctr_prediction.visualization import (
    plot_confusion_matrix,
    plot_feature_importance,
    plot_model_comparison,
    plot_roc_curve,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed arguments namespace.
    """
    parser = argparse.ArgumentParser(description="Train CTR models")
    parser.add_argument("--train-path", required=True)
    parser.add_argument("--output-dir", default="artifacts")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    """Entry point for training and evaluation.

    Returns:
        None.
    """
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = Path("plots")
    plots_dir.mkdir(parents=True, exist_ok=True)

    feature_config = FeatureConfig()
    training_config = TrainingConfig(
        test_size=args.test_size, random_state=args.random_state
    )

    data = load_dataset(args.train_path, feature_config)
    train_data, val_data = train_test_split(
        data,
        test_size=training_config.test_size,
        random_state=training_config.random_state,
        stratify=data[feature_config.target_col],
    )

    engineer = FeatureEngineer(feature_config)
    train_features = engineer.fit_transform(train_data)
    val_features = engineer.transform(val_data)

    X_train, y_train = split_features_target(
        train_features,
        target_col=feature_config.target_col,
        drop_cols=feature_config.drop_cols,
    )
    X_val, y_val = split_features_target(
        val_features,
        target_col=feature_config.target_col,
        drop_cols=feature_config.drop_cols,
    )

    categorical_cols = _categorical_columns(feature_config)
    preprocessor, categorical_cols, numeric_cols = build_preprocessor(
        X_train, categorical_cols
    )

    X_train_proc = preprocessor.fit_transform(X_train)
    X_val_proc = preprocessor.transform(X_val)

    models = build_models(
        y_train=y_train.to_numpy(),
        random_state=training_config.random_state,
        n_jobs=training_config.n_jobs,
    )
    fitted = fit_models(models, X_train_proc, y_train.to_numpy())

    metrics = evaluate_models(fitted, X_val_proc, y_val.to_numpy())
    metrics_df = pd.DataFrame(metrics).T
    metrics_df.sort_values(by="roc_auc", ascending=False, inplace=True)
    metrics_path = output_dir / "metrics.csv"
    metrics_df.to_csv(metrics_path, index=True)

    best_model_name = metrics_df.index[0]
    best_model = fitted[best_model_name]

    cm = confusion_matrix_data(best_model, X_val_proc, y_val.to_numpy())
    fpr, tpr, _ = roc_curve_data(best_model, X_val_proc, y_val.to_numpy())

    plot_model_comparison(metrics_df, plots_dir / "model_comparison.png")
    plot_confusion_matrix(cm, plots_dir / "confusion_matrix.png")
    plot_roc_curve(fpr, tpr, plots_dir / "roc_curve.png")

    feature_names = preprocessor.get_feature_names_out()
    plot_feature_importance(
        best_model,
        feature_names,
        plots_dir / "feature_importance.png",
        top_n=training_config.max_features_plot,
    )

    joblib.dump(best_model, output_dir / "best_model.joblib")
    joblib.dump(preprocessor, output_dir / "preprocessor.joblib")
    joblib.dump(engineer, output_dir / "feature_engineer.joblib")

    _save_feature_manifest(
        output_dir / "feature_manifest.csv",
        categorical_cols,
        numeric_cols,
    )


def _categorical_columns(feature_config: FeatureConfig) -> List[str]:
    """Build list of categorical feature names.

    Args:
        feature_config: Feature engineering configuration.

    Returns:
        List of categorical column names.
    """
    interactions = [
        f"{left}_{right}_interaction"
        for left, right in feature_config.interaction_pairs
    ]
    return (
        feature_config.base_categorical_cols
        + interactions
        + ["time_of_day"]
    )


def _save_feature_manifest(
    path: Path,
    categorical_cols: List[str],
    numeric_cols: List[str],
) -> None:
    """Persist a feature manifest to CSV.

    Args:
        path: Output path for the manifest.
        categorical_cols: List of categorical features.
        numeric_cols: List of numeric features.

    Returns:
        None.
    """
    manifest = pd.DataFrame(
        {
            "feature": categorical_cols + numeric_cols,
            "type": ["categorical"] * len(categorical_cols)
            + ["numeric"] * len(numeric_cols),
        }
    )
    manifest.to_csv(path, index=False)


if __name__ == "__main__":
    main()
