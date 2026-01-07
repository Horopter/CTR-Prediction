# CTR Prediction

A production-grade CTR prediction pipeline with feature engineering, leakage-
aware aggregated features, imbalance handling, and model evaluation focused on
ROC-AUC and F1.

## Project Structure

- `src/ctr_prediction/`: core pipeline modules
- `artifacts/`: trained models, preprocessors, metrics
- `plots/`: evaluation charts and feature importance
- `reports/`: tabular results and configuration snapshots
- `requirements.txt`: runtime dependencies

## Data

Place the provided CSVs under `data/`:

- `data/Ad_Click_prediction_train.csv`
- `data/Ad_Click_prediciton_test.csv`

The repository ignores these files by default. Remove them from `.gitignore`
if you plan to version the data.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Train + Evaluate

```bash
python -m ctr_prediction.train \
  --train-path Ad_Click_prediction_train.csv \
  --output-dir artifacts
```

This produces:

- `artifacts/metrics.csv`
- `artifacts/best_model.joblib`
- `artifacts/preprocessor.joblib`
- `plots/` with model comparison, ROC, and confusion matrix

## EDA

```bash
python -m ctr_prediction.eda \
  --train-path Ad_Click_prediction_train.csv \
  --output-dir reports \
  --plots-dir plots
```

## Predict on Test

```bash
python -m ctr_prediction.predict \
  --test-path Ad_Click_prediciton_test.csv \
  --model-path artifacts/best_model.joblib \
  --preprocessor-path artifacts/preprocessor.joblib \
  --output-path artifacts/predictions.csv
```

## Notes on Leakage

Aggregated CTR features are computed with out-of-fold statistics in training
and with full-train statistics for validation/test to reduce leakage.

## Model Suite

- Logistic Regression (class-weighted)
- Random Forest (class-weighted)
- Balanced Random Forest (undersampling)
- HistGradientBoosting (sample-weighted)
- XGBoost (if installed)

## GitHub

Create a repo named `CTR-Prediction`, then add it as a remote:

```bash
git init
git add .
git commit -m "Initial CTR pipeline"
git remote add origin git@github.com:<your-user>/CTR-Prediction.git
git push -u origin main
```
