"""Train and evaluate CTR models."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.utils.class_weight import compute_class_weight

from ctr_prediction.config import FeatureConfig, TrainingConfig
from ctr_prediction.data import load_dataset
from ctr_prediction.evaluation import (
    calibration_curve_data,
    cv_residuals,
    cv_roc_auc_scores,
    confusion_matrix_data,
    evaluate_models,
    predict_proba_safe,
    rfe_cv_roc_auc,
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
    plot_calibration_curve,
    plot_cv_roc_auc,
    plot_feature_importance,
    plot_model_comparison,
    plot_roc_curve,
    plot_residuals,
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

    y_train_array = y_train.to_numpy()
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=training_config.random_state,
    )
    classes = np.unique(y_train_array)
    weights = compute_class_weight(
        class_weight="balanced", classes=classes, y=y_train_array
    )
    class_weight = {cls: weight for cls, weight in zip(classes, weights)}

    base_model = LogisticRegression(
        solver="saga",
        max_iter=500,
        class_weight=class_weight,
        n_jobs=training_config.n_jobs,
    )

    cv_scores_full = cv_roc_auc_scores(
        base_model, X_train_proc, y_train_array, cv
    )
    cv_scores_full["scenario"] = "full_features"
    residuals_full = cv_residuals(
        base_model, X_train_proc, y_train_array, cv
    )
    residuals_full["scenario"] = "full_features"

    rfe_candidates = _rfe_feature_counts(X_train_proc.shape[1])
    rfe_scores_list = []
    residuals_list = []

    for n_features in rfe_candidates:
        scores, residuals = rfe_cv_roc_auc(
            base_model,
            X_train_proc,
            y_train_array,
            cv,
            n_features=n_features,
        )
        scenario = f"rfe_{n_features}"
        scores["scenario"] = scenario
        residuals["scenario"] = scenario
        rfe_scores_list.append(scores)
        residuals_list.append(residuals)

    cv_scores_all = pd.concat(
        [cv_scores_full] + rfe_scores_list, ignore_index=True
    )
    residuals_all = pd.concat(
        [residuals_full] + residuals_list, ignore_index=True
    )

    cv_scores_all.to_csv(
        output_dir / "cv_roc_auc.csv", index=False
    )
    residuals_all.to_csv(
        output_dir / "cv_residuals.csv", index=False
    )

    plot_cv_roc_auc(
        cv_scores_all, plots_dir / "cv_roc_auc.png"
    )
    plot_residuals(
        residuals_all, plots_dir / "residuals.png"
    )

    val_scores = (
        cv_scores_all[cv_scores_all["split"] == "val"]
        .groupby("scenario")["roc_auc"]
        .mean()
    )
    full_score = float(val_scores.loc["full_features"])
    best_scenario = val_scores.idxmax()
    use_rfe = (
        best_scenario != "full_features"
        and float(val_scores[best_scenario] - full_score) >= 0.002
    )
    rfe_selector = None
    if use_rfe:
        n_features = int(best_scenario.split("_")[1])
        rfe_selector = RFE(
            estimator=clone(base_model),
            n_features_to_select=n_features,
            step=0.1,
        )
        rfe_selector.fit(X_train_proc, y_train_array)
        X_train_proc = rfe_selector.transform(X_train_proc)
        X_val_proc = rfe_selector.transform(X_val_proc)

    models = build_models(
        y_train=y_train_array,
        random_state=training_config.random_state,
        n_jobs=training_config.n_jobs,
    )
    fitted = fit_models(models, X_train_proc, y_train_array)

    metrics = evaluate_models(fitted, X_val_proc, y_val.to_numpy())
    metrics_df = pd.DataFrame(metrics).T
    metrics_df.sort_values(by="roc_auc", ascending=False, inplace=True)
    metrics_path = output_dir / "metrics.csv"
    metrics_df.to_csv(metrics_path, index=True)

    threshold_rows = []
    thresholds = np.linspace(0.01, 0.99, 99)
    for name, model in fitted.items():
        probs = predict_proba_safe(model, X_val_proc)
        best_threshold, best_f1 = find_best_threshold_precision_first(
            y_val.to_numpy(), probs, thresholds=thresholds
        )
        threshold_rows.append(
            {
                "model": name,
                "best_threshold": best_threshold,
                "best_f1": best_f1,
            }
        )

    threshold_df = pd.DataFrame(threshold_rows).set_index("model")
    threshold_df["base_f1"] = metrics_df["f1"]
    threshold_df["f1_gain"] = (
        threshold_df["best_f1"] - threshold_df["base_f1"]
    )
    threshold_df["roc_auc"] = metrics_df["roc_auc"]
    threshold_df.to_csv(output_dir / "thresholds.csv")

    best_model_name = metrics_df.index[0]
    best_model = fitted[best_model_name]

    calibration_rows = []
    calibration_points = []
    calibrated_models = {}

    base_probs = predict_proba_safe(best_model, X_val_proc)
    base_auc = roc_auc_score(y_val.to_numpy(), base_probs)
    base_threshold, base_f1 = find_best_threshold_precision_first(
        y_val.to_numpy(), base_probs
    )
    scenario_thresholds = {"base": base_threshold}
    calibration_rows.append(
        {
            "scenario": "base",
            "roc_auc": base_auc,
            "f1": base_f1,
            "threshold": base_threshold,
        }
    )
    base_curve = calibration_curve_data(
        y_val.to_numpy(), base_probs
    )
    base_curve["scenario"] = "base"
    calibration_points.append(base_curve)

    for method in ("sigmoid", "isotonic"):
        try:
            calibrator = CalibratedClassifierCV(
                estimator=clone(best_model),
                method=method,
                cv=5,
            )
        except TypeError:
            calibrator = CalibratedClassifierCV(
                base_estimator=clone(best_model),
                method=method,
                cv=5,
            )
        calibrator.fit(X_train_proc, y_train_array)
        calibrated_models[method] = calibrator

        probs = calibrator.predict_proba(X_val_proc)[:, 1]
        auc = roc_auc_score(y_val.to_numpy(), probs)
        threshold, f1 = find_best_threshold_precision_first(
            y_val.to_numpy(), probs
        )
        scenario_thresholds[method] = threshold
        calibration_rows.append(
            {
                "scenario": method,
                "roc_auc": auc,
                "f1": f1,
                "threshold": threshold,
            }
        )
        curve = calibration_curve_data(y_val.to_numpy(), probs)
        curve["scenario"] = method
        calibration_points.append(curve)

    calibration_df = pd.DataFrame(calibration_rows).set_index("scenario")
    calibration_df.to_csv(output_dir / "calibration_metrics.csv")
    calibration_points_df = pd.concat(
        calibration_points, ignore_index=True
    )
    calibration_points_df.to_csv(
        output_dir / "calibration_curve.csv", index=False
    )
    plot_calibration_curve(
        calibration_points_df,
        plots_dir / "calibration_curve.png",
    )
    calibration_residuals = [
        pd.DataFrame(
            {
                "residual": y_val.to_numpy() - base_probs,
                "scenario": "base",
            }
        )
    ]
    for name, model in calibrated_models.items():
        probs = model.predict_proba(X_val_proc)[:, 1]
        calibration_residuals.append(
            pd.DataFrame(
                {
                    "residual": y_val.to_numpy() - probs,
                    "scenario": name,
                }
            )
        )
    calibration_residuals_df = pd.concat(
        calibration_residuals, ignore_index=True
    )
    calibration_residuals_df.to_csv(
        output_dir / "calibration_residuals.csv", index=False
    )
    plot_residuals(
        calibration_residuals_df,
        plots_dir / "calibration_residuals.png",
    )

    best_calibration = calibration_df.sort_values(
        by=["roc_auc", "f1"], ascending=False
    ).iloc[0]
    best_calibration_name = str(best_calibration.name)
    _segment_calibration_metrics(
        val_data,
        y_val.to_numpy(),
        base_probs,
        calibrated_models,
        scenario_thresholds,
        best_calibration_name,
        X_val_proc,
        output_dir / "calibration_segments.csv",
    )
    use_calibrated = (
        best_calibration.name != "base"
        and float(best_calibration["roc_auc"]) >= base_auc - 0.002
        and float(best_calibration["f1"]) >= base_f1 - 0.002
    )
    if use_calibrated:
        best_model = calibrated_models[best_calibration.name]

    cm = confusion_matrix_data(best_model, X_val_proc, y_val.to_numpy())
    fpr, tpr, _ = roc_curve_data(best_model, X_val_proc, y_val.to_numpy())

    plot_model_comparison(metrics_df, plots_dir / "model_comparison.png")
    plot_confusion_matrix(cm, plots_dir / "confusion_matrix.png")
    plot_roc_curve(fpr, tpr, plots_dir / "roc_curve.png")

    feature_names = preprocessor.get_feature_names_out()
    if rfe_selector is not None:
        feature_names = feature_names[rfe_selector.support_]
    plot_feature_importance(
        best_model,
        feature_names,
        plots_dir / "feature_importance.png",
        top_n=training_config.max_features_plot,
    )

    joblib.dump(best_model, output_dir / "best_model.joblib")
    joblib.dump(preprocessor, output_dir / "preprocessor.joblib")
    joblib.dump(engineer, output_dir / "feature_engineer.joblib")
    if rfe_selector is not None:
        joblib.dump(rfe_selector, output_dir / "rfe_selector.joblib")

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


def find_best_threshold_precision_first(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: np.ndarray | None = None,
) -> tuple[float, float]:
    """Find threshold that maximizes F1 with precision priority.

    Args:
        y_true: True binary labels.
        y_prob: Predicted probabilities.
        thresholds: Optional array of thresholds to scan.

    Returns:
        Tuple of (best_threshold, best_f1).
    """
    thresholds = thresholds or np.linspace(0.01, 0.99, 99)
    best_threshold = 0.5
    best_f1 = -1.0
    best_precision = -1.0
    found_priority = False

    for threshold in thresholds:
        preds = (y_prob >= threshold).astype(int)
        tp = int(((preds == 1) & (y_true == 1)).sum())
        fp = int(((preds == 1) & (y_true == 0)).sum())
        fn = int(((preds == 0) & (y_true == 1)).sum())
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall)
            else 0.0
        )
        meets_priority = precision >= recall
        if meets_priority:
            if (
                not found_priority
                or f1 > best_f1
                or (f1 == best_f1 and precision > best_precision)
            ):
                best_threshold = float(threshold)
                best_f1 = float(f1)
                best_precision = float(precision)
            found_priority = True
            continue

        if not found_priority and (
            f1 > best_f1
            or (f1 == best_f1 and precision > best_precision)
        ):
            best_threshold = float(threshold)
            best_f1 = float(f1)
            best_precision = float(precision)

    return best_threshold, best_f1


def _safe_metric(
    metric_fn,
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> float:
    """Compute a metric while handling single-class edge cases.

    Args:
        metric_fn: Metric function to evaluate.
        y_true: True labels.
        y_prob: Predicted probabilities.

    Returns:
        Metric value or NaN when undefined.
    """
    try:
        return float(metric_fn(y_true, y_prob))
    except ValueError:
        return float("nan")


def _segment_calibration_metrics(
    val_data: pd.DataFrame,
    y_val: np.ndarray,
    base_probs: np.ndarray,
    calibrated_models: dict,
    scenario_thresholds: dict,
    best_calibration_name: str,
    X_val_proc: np.ndarray,
    output_path: Path,
) -> None:
    """Compute calibration metrics by segment for base and calibrated models.

    Args:
        val_data: Raw validation data with segment columns.
        y_val: Validation targets.
        base_probs: Base model probabilities.
        calibrated_models: Mapping of calibration name to model.
        scenario_thresholds: Mapping of scenario to decision threshold.
        best_calibration_name: Best calibration scenario label.
        X_val_proc: Preprocessed validation features.
        output_path: CSV output path for segment metrics.

    Returns:
        None.
    """
    segment_cols = ["product_category_1", "gender", "age_level"]
    min_segment_size = 200

    scenario_probs = {"base": base_probs}
    if best_calibration_name in calibrated_models:
        scenario_probs[best_calibration_name] = (
            calibrated_models[best_calibration_name]
            .predict_proba(X_val_proc)[:, 1]
        )

    segment_rows = []
    for col in segment_cols:
        if col not in val_data.columns:
            continue
        series = val_data[col].astype("string").fillna("Missing")
        top_values = series.value_counts().head(5).index
        for value in top_values:
            mask = series == value
            count = int(mask.sum())
            if count < min_segment_size:
                continue
            mask_array = mask.to_numpy()
            y_seg = y_val[mask_array]
            click_rate = float(y_seg.mean()) if count else float("nan")
            for scenario, probs in scenario_probs.items():
                seg_probs = probs[mask_array]
                threshold = float(
                    scenario_thresholds.get(scenario, 0.5)
                )
                seg_preds = (seg_probs >= threshold).astype(int)
                segment_rows.append(
                    {
                        "segment_col": col,
                        "segment_value": str(value),
                        "scenario": scenario,
                        "count": count,
                        "click_rate": click_rate,
                        "roc_auc": _safe_metric(
                            roc_auc_score, y_seg, seg_probs
                        ),
                        "f1": f1_score(
                            y_seg, seg_preds, zero_division=0
                        ),
                    }
                )

    if segment_rows:
        pd.DataFrame(segment_rows).to_csv(
            output_path, index=False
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


def _rfe_feature_counts(num_features: int) -> List[int]:
    """Choose candidate feature counts for RFE evaluation.

    Args:
        num_features: Total number of features.

    Returns:
        Sorted list of candidate feature counts.
    """
    candidates = {
        max(5, int(num_features * 0.5)),
        max(5, int(num_features * 0.75)),
        max(5, int(num_features * 0.9)),
    }
    return sorted({c for c in candidates if c < num_features})


if __name__ == "__main__":
    main()
