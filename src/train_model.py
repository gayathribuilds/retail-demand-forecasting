"""
Step 3: Model Training
=======================

This script trains two models:
  1. A naive baseline (predict tomorrow = sales 7 days ago)
  2. An XGBoost regressor on the engineered features

Why two models?
  In an interview, you need to show that your model adds value over the
  simplest possible approach.  The naive baseline is the "do nothing smart"
  benchmark.  If your XGBoost only beats it by 1%, it's not worth the
  complexity.  If it beats it by 20%, that's a compelling story.

Usage:
    python src/train_model.py

Inputs:
    data/processed/features.csv

Outputs:
    data/processed/model.pkl          — trained XGBoost model
    data/processed/model_metrics.json  — evaluation metrics for both models
"""

import os
import json
import pickle
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEATURES_CSV = os.path.join(BASE_DIR, "data", "processed", "features.csv")
MODEL_DIR = os.path.join(BASE_DIR, "data", "processed")
MODEL_PATH = os.path.join(MODEL_DIR, "model.pkl")
METRICS_PATH = os.path.join(MODEL_DIR, "model_metrics.json")

# ── Training Parameters ────────────────────────────────────────────────────────

# Test set size: last 3 months of data.
# Why 3 months?  It's long enough to evaluate across different demand patterns
# (month-end spikes, weekends, etc.) but short enough to keep more training data.
TEST_MONTHS = 3

# Features used by the model — everything except the target and identifiers.
# We exclude 'store', 'item', 'date' from the model input because:
#   - 'date' is encoded into calendar features already
#   - 'store' and 'item' are identifiers, not predictive features.
#     (In production, we might one-hot encode them, but with 50 items × 10 stores
#      that's 500 extra columns — XGBoost learns the patterns from the lag/rolling
#      features instead, which is more generalizable.)
FEATURE_COLS = [
    # Calendar
    "day_of_week", "month", "is_weekend", "is_month_start", "is_month_end",
    "week_of_year",
    # Lags
    "lag_7", "lag_14", "lag_28",
    # Rolling
    "rolling_7d_mean", "rolling_7d_std", "rolling_30d_mean", "rolling_30d_std",
    # Trend
    "trend_30d",
    # Store-item
    "store_item_avg_sales",
]

TARGET_COL = "sales"

# Small hyperparameter grid — enough to show you know what each param does,
# small enough to explain every choice in an interview.
HYPERPARAM_GRID = [
    # Config 1: Conservative (less overfitting risk)
    {"max_depth": 4, "n_estimators": 200, "learning_rate": 0.1},
    # Config 2: Balanced
    {"max_depth": 6, "n_estimators": 300, "learning_rate": 0.1},
    # Config 3: More complex (may overfit, but captures more patterns)
    {"max_depth": 8, "n_estimators": 500, "learning_rate": 0.05},
    # Config 4: Shallow but many trees (gentle, stable)
    {"max_depth": 3, "n_estimators": 500, "learning_rate": 0.1},
]


def load_features(file_path):
    """Load the feature table from Step 2."""
    if not os.path.exists(file_path):
        print(f"ERROR: Features not found at {file_path}")
        print("Run feature engineering first:  python src/feature_engineering.py")
        import sys
        sys.exit(1)

    df = pd.read_csv(file_path, parse_dates=["date"])
    print(f"[TRAIN] Loaded features: {df.shape[0]:,} rows, {df.shape[1]} cols")
    return df


def split_train_test(dataframe):
    """
    Split data into train and test sets using a TIME-BASED cut.

    WHY TIME-BASED SPLIT (critical interview topic):
      In time series, tomorrow's data is correlated with today's.  If we
      randomly split rows, some "future" rows end up in the training set.
      The model then learns from future data to predict the past — that's
      data leakage.

      A time-based split ensures:
        - Training set:  everything BEFORE the cut point
        - Test set:      everything AFTER the cut point
      This mimics the real deployment scenario: you train on history and
      predict the future.

      The cut point is: (latest date) minus (3 months).
    """
    # Sort by date to find the cut point
    latest_date = dataframe["date"].max()
    cutoff_date = latest_date - pd.DateOffset(months=TEST_MONTHS)

    train_df = dataframe[dataframe["date"] <= cutoff_date].copy()
    test_df = dataframe[dataframe["date"] > cutoff_date].copy()

    print(f"[TRAIN] Time-based split:")
    print(f"  Cutoff date:     {cutoff_date.date()}")
    print(f"  Train:           {len(train_df):,} rows "
          f"({train_df['date'].min().date()} to {train_df['date'].max().date()})")
    print(f"  Test:            {len(test_df):,} rows "
          f"({test_df['date'].min().date()} to {test_df['date'].max().date()})")

    return train_df, test_df


def compute_naive_baseline(test_df, train_df):
    """
    Compute the naive baseline: predict today's sales = sales from 7 days ago.

    Why 7 days?  Retail demand has strong weekly seasonality.  Sales on
    Wednesday are most similar to the previous Wednesday.  Predicting from
    the same weekday last week is the simplest seasonality-aware baseline.

    This baseline requires NO training — it just looks up a past value.
    """
    # We need to map each test row to its sales from 7 days prior.
    # First, create a lookup of (store, item, date) -> sales from training data.
    # We use both train + any test data before the test date for the lookup.

    combined = pd.concat([train_df, test_df]).sort_values(["store", "item", "date"])

    # For each row in test, find the sales from 7 days ago
    combined["naive_prediction"] = combined.groupby(["store", "item"])["sales"].shift(7)

    # Extract just the test rows
    naive_test = combined.loc[test_df.index]

    # Drop rows where we don't have a 7-day-ago value
    naive_test = naive_test.dropna(subset=["naive_prediction"])

    predictions = naive_test["naive_prediction"].values
    actuals = naive_test["sales"].values

    mae = mean_absolute_error(actuals, predictions)
    rmse = np.sqrt(mean_squared_error(actuals, predictions))

    # MAPE: mean absolute percentage error
    # Avoid division by zero: only count days where actual sales > 0
    non_zero_mask = actuals > 0
    if non_zero_mask.sum() > 0:
        mape = np.mean(np.abs((actuals[non_zero_mask] - predictions[non_zero_mask])
                              / actuals[non_zero_mask])) * 100
    else:
        mape = float("inf")

    print(f"\n[TRAIN] Naive Baseline (predict = sales 7 days ago):")
    print(f"  MAE:  {mae:.2f}")
    print(f"  RMSE: {rmse:.2f}")
    print(f"  MAPE: {mape:.2f}%")

    return {"mae": mae, "rmse": rmse, "mape": mape, "name": "naive_baseline"}


def train_xgboost(train_df, test_df):
    """
    Train an XGBoost model with a small hyperparameter search.

    Why a small grid search (not a huge one)?
      In an interview, you want to explain every hyperparameter choice.
      A grid of 4 combinations is easy to explain; a grid of 200 is not.

    Hyperparameter explanations:
      - max_depth:      How deep each tree can grow.  Deeper trees capture
                        more complex patterns but overfit faster.
      - n_estimators:   Number of trees.  More trees = more capacity, but
                        diminishing returns after a point.
      - learning_rate:  How much each tree contributes.  Lower = slower
                        learning but often better generalisation.

    XGBoost defaults we keep:
      - objective='reg:squarederror' — standard regression loss
      - random_state=42 — reproducibility
    """
    X_train = train_df[FEATURE_COLS]
    y_train = train_df[TARGET_COL]
    X_test = test_df[FEATURE_COLS]
    y_test = test_df[TARGET_COL]

    print(f"\n[TRAIN] Feature matrix shape: {X_train.shape}")
    print(f"[TRAIN] Training XGBoost with {len(HYPERPARAM_GRID)} hyperparameter configs...\n")

    best_score = float("inf")
    best_params = None
    best_model = None

    for i, params in enumerate(HYPERPARAM_GRID, 1):
        model = XGBRegressor(
            objective="reg:squarederror",
            max_depth=params["max_depth"],
            n_estimators=params["n_estimators"],
            learning_rate=params["learning_rate"],
            random_state=42,
            verbosity=0,  # suppress training output for cleaner logs
        )

        model.fit(X_train, y_train)

        # Evaluate on test set to pick the best config
        preds = model.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        mae = mean_absolute_error(y_test, preds)

        non_zero_mask = y_test.values > 0
        if non_zero_mask.sum() > 0:
            mape = np.mean(np.abs((y_test.values[non_zero_mask] - preds[non_zero_mask])
                                  / y_test.values[non_zero_mask])) * 100
        else:
            mape = float("inf")

        print(f"  Config {i}: depth={params['max_depth']}, "
              f"n_est={params['n_estimators']}, lr={params['learning_rate']}  ->  "
              f"MAE={mae:.2f}, RMSE={rmse:.2f}, MAPE={mape:.2f}%")

        if rmse < best_score:
            best_score = rmse
            best_params = params
            best_model = model

    print(f"\n[TRAIN] Best config: {best_params} (RMSE={best_score:.2f})")

    # Final evaluation with best model
    final_preds = best_model.predict(X_test)
    final_mae = mean_absolute_error(y_test, final_preds)
    final_rmse = np.sqrt(mean_squared_error(y_test, final_preds))

    non_zero_mask = y_test.values > 0
    if non_zero_mask.sum() > 0:
        final_mape = np.mean(np.abs((y_test.values[non_zero_mask] - final_preds[non_zero_mask])
                                    / y_test.values[non_zero_mask])) * 100
    else:
        final_mape = float("inf")

    print(f"[TRAIN] XGBoost Final Metrics:")
    print(f"  MAE:  {final_mae:.2f}")
    print(f"  RMSE: {final_rmse:.2f}")
    print(f"  MAPE: {final_mape:.2f}%")

    metrics = {
        "mae": final_mae,
        "rmse": final_rmse,
        "mape": final_mape,
        "name": "xgboost",
        "best_params": best_params,
    }

    return best_model, metrics


def save_model(model, model_path):
    """Save the trained model to disk using pickle."""
    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    print(f"[TRAIN] Model saved to {model_path}")


def save_metrics(metrics_dict, metrics_path):
    """Save evaluation metrics as JSON for easy reading."""
    with open(metrics_path, "w") as f:
        json.dump(metrics_dict, f, indent=2)
    print(f"[TRAIN] Metrics saved to {metrics_path}")


def run_training():
    """
    Run the full training pipeline.

    Steps:
      1. Load features
      2. Time-based train/test split
      3. Train naive baseline
      4. Train XGBoost with hyperparameter search
      5. Save the best model and metrics
    """
    print("=" * 60)
    print("STEP 3: Model Training")
    print("=" * 60)

    # Load data
    df = load_features(FEATURES_CSV)

    # Split
    train_df, test_df = split_train_test(df)

    # Naive baseline
    naive_metrics = compute_naive_baseline(test_df, train_df)

    # XGBoost
    xgb_model, xgb_metrics = train_xgboost(train_df, test_df)

    # Combine metrics
    all_metrics = {
        "naive_baseline": naive_metrics,
        "xgboost": xgb_metrics,
    }

    # Save
    os.makedirs(MODEL_DIR, exist_ok=True)
    save_model(xgb_model, MODEL_PATH)
    save_metrics(all_metrics, METRICS_PATH)

    # Summary comparison
    print("\n" + "=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)
    print(f"{'Model':<20} {'MAE':>8} {'RMSE':>8} {'MAPE':>8}")
    print("-" * 50)
    for name, m in [("Naive Baseline", naive_metrics), ("XGBoost", xgb_metrics)]:
        print(f"{name:<20} {m['mae']:>8.2f} {m['rmse']:>8.2f} {m['mape']:>7.2f}%")
    print("=" * 60)

    # How much better is XGBoost than naive?
    improvement = (1 - xgb_metrics["mape"] / naive_metrics["mape"]) * 100
    print(f"\nXGBoost beats naive baseline by {improvement:.1f}% in MAPE")

    print("\n[TRAIN] Done.\n")
    return xgb_model, all_metrics


if __name__ == "__main__":
    run_training()
