"""Generate CTR predictions for the test set."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from ctr_prediction.config import FeatureConfig
from ctr_prediction.data import load_dataset
from ctr_prediction.evaluation import predict_proba_safe
from ctr_prediction.preprocessing import split_features_target


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed arguments namespace.
    """
    parser = argparse.ArgumentParser(description="Generate CTR predictions")
    parser.add_argument("--test-path", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--preprocessor-path", required=True)
    parser.add_argument(
        "--feature-engineer-path",
        default="artifacts/feature_engineer.joblib",
    )
    parser.add_argument("--output-path", required=True)
    return parser.parse_args()


def main() -> None:
    """Entry point for generating predictions.

    Returns:
        None.
    """
    args = parse_args()
    feature_config = FeatureConfig()

    data = load_dataset(args.test_path, feature_config)
    engineer = joblib.load(args.feature_engineer_path)
    preprocessor = joblib.load(args.preprocessor_path)
    model = joblib.load(args.model_path)

    features = engineer.transform(data)
    X_test, _ = split_features_target(
        features,
        target_col=feature_config.target_col,
        drop_cols=feature_config.drop_cols,
        require_target=False,
    )

    X_test_proc = preprocessor.transform(X_test)
    probabilities = predict_proba_safe(model, X_test_proc)

    output = pd.DataFrame(
        {
            "session_id": data["session_id"],
            "is_click_proba": probabilities,
        }
    )

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)


if __name__ == "__main__":
    main()
