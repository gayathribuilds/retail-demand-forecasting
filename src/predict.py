"""
Step 5: Demand Prediction & Inventory Risk Flagging
=====================================================

This script generates next-period demand forecasts for every store-item
combination and flags those at risk of stockout or overstock.

This is the most business-critical step — it translates the model's
predictions into actionable inventory decisions.

Usage:
    python src/predict.py

Inputs:
    data/processed/features.csv
    data/processed/model.pkl

Outputs:
    data/processed/forecasts.csv          — forecast for every store-item
    data/processed/risk_flags.csv         — flagged store-items (stockout/overstock)
"""

import os
import pickle
import pandas as pd
import numpy as np

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEATURES_CSV = os.path.join(BASE_DIR, "data", "processed", "features.csv")
CLEAN_CSV = os.path.join(BASE_DIR, "data", "processed", "clean_sales.csv")
MODEL_PATH = os.path.join(BASE_DIR, "data", "processed", "model.pkl")
FORECAST_CSV = os.path.join(BASE_DIR, "data", "processed", "forecasts.csv")
RISK_CSV = os.path.join(BASE_DIR, "data", "processed", "risk_flags.csv")

# ── Risk Thresholds ────────────────────────────────────────────────────────────

# Stockout risk: predicted demand > current average by this factor.
# Why 25%?  If demand is expected to exceed the recent average by 25% or more,
# the current inventory level is likely insufficient.  This threshold is
# conservative — a planner can adjust it based on their safety-stock policy.
STOCKOUT_THRESHOLD = 1.25

# Overstock risk: predicted demand < current average by this factor.
# Why 75%?  If demand is expected to drop to 75% or less of the recent average,
# the current inventory level is likely too high, tying up capital and storage.
OVERSTOCK_THRESHOLD = 0.75

# Rolling window for baseline calculation (days).
# Why 7 days?  A one-week baseline is responsive enough to catch recent shifts
# while stable enough to avoid overreacting to single-day fluctuations.
BASELINE_WINDOW = 7

# ── Feature columns (must match training) ─────────────────────────────────────
FEATURE_COLS = [
    "day_of_week", "month", "is_weekend", "is_month_start", "is_month_end",
    "week_of_year",
    "lag_7", "lag_14", "lag_28",
    "rolling_7d_mean", "rolling_7d_std", "rolling_30d_mean", "rolling_30d_std",
    "trend_30d",
    "store_item_avg_sales",
]


def load_model():
    """Load the trained XGBoost model."""
    if not os.path.exists(MODEL_PATH):
        print("ERROR: Model not found. Run training first:  python src/train_model.py")
        import sys
        sys.exit(1)

    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    print("[PREDICT] Loaded trained model")
    return model


def load_latest_features():
    """
    Load the features for the most recent date for each store-item.

    Why the latest date?  To forecast the next period, we need the most
    recent feature values (lags, rolling averages, etc.) for each store-item
    combo.
    """
    features_df = pd.read_csv(FEATURES_CSV, parse_dates=["date"])

    # Get the latest date per store-item
    latest_features = (
        features_df
        .sort_values("date")
        .groupby(["store", "item"])
        .last()
        .reset_index()
    )

    print(f"[PREDICT] Loaded latest features for {len(latest_features)} store-item combos")
    return latest_features


def generate_forecasts(model, latest_features):
    """
    Generate next-period demand forecasts using the trained model.

    For each store-item combo, we use the latest available features to
    predict what the demand will be in the next period.
    """
    X = latest_features[FEATURE_COLS]
    latest_features["predicted_demand"] = model.predict(X)

    # Ensure no negative predictions (you can't sell negative units)
    latest_features["predicted_demand"] = latest_features["predicted_demand"].clip(lower=0)

    print(f"[PREDICT] Generated forecasts for {len(latest_features)} store-item combos")
    print(f"  Average predicted demand: {latest_features['predicted_demand'].mean():.1f} units")
    print(f"  Min predicted demand:     {latest_features['predicted_demand'].min():.1f} units")
    print(f"  Max predicted demand:     {latest_features['predicted_demand'].max():.1f} units")

    return latest_features


def compute_baseline(forecast_df):
    """
    Compute the recent baseline (7-day rolling average) for each store-item.

    Why: We need a reference point to determine whether the predicted demand
    represents an increase or decrease compared to recent levels.  The 7-day
    rolling mean from the features serves as this baseline.
    """
    # The rolling_7d_mean is already computed in feature engineering and
    # represents the 7-day average ending yesterday.  This is our baseline.
    forecast_df["baseline_demand"] = forecast_df["rolling_7d_mean"]

    # Also use the 30-day average as a secondary baseline for comparison
    forecast_df["baseline_30d"] = forecast_df["rolling_30d_mean"]

    return forecast_df


def flag_risks(forecast_df):
    """
    Flag each store-item combo as Stockout Risk, Overstock Risk, or Normal.

    How the flagging works:
      1. We compare the predicted demand to the recent baseline (7-day avg).
      2. If predicted > baseline × 1.25  →  Stockout Risk
         (demand is spiking — current inventory may not be enough)
      3. If predicted < baseline × 0.75  →  Overstock Risk
         (demand is dropping — current inventory may be too much)
      4. Otherwise → Normal

    Why these thresholds?
      - 25% buffer is a common retail rule-of-thumb for safety stock.
      - The planner can adjust these thresholds in the code or via the
        Streamlit dashboard.
    """
    conditions = [
        # Condition 1: predicted demand significantly exceeds baseline
        forecast_df["predicted_demand"] > forecast_df["baseline_demand"] * STOCKOUT_THRESHOLD,
        # Condition 2: predicted demand falls significantly below baseline
        forecast_df["predicted_demand"] < forecast_df["baseline_demand"] * OVERSTOCK_THRESHOLD,
    ]
    choices = ["Stockout Risk", "Overstock Risk"]

    forecast_df["risk_flag"] = np.select(conditions, choices, default="Normal")

    # Count flags
    flag_counts = forecast_df["risk_flag"].value_counts()
    print(f"\n[PREDICT] Risk Flag Distribution:")
    for flag, count in flag_counts.items():
        pct = 100 * count / len(forecast_df)
        print(f"  {flag:<20} {count:>5} ({pct:.1f}%)")

    return forecast_df


def compute_risk_details(forecast_df):
    """
    Add useful columns for the planner to understand the risk.

    Why: A raw "Stockout Risk" label isn't actionable.  The planner needs
    to know HOW MUCH demand is expected to change and HOW URGENT the
    situation is.
    """
    # Percentage change from baseline
    forecast_df["demand_change_pct"] = (
        (forecast_df["predicted_demand"] - forecast_df["baseline_demand"])
        / forecast_df["baseline_demand"].replace(0, np.nan) * 100
    )

    # Gap: how many units above/below baseline
    forecast_df["demand_gap_units"] = (
        forecast_df["predicted_demand"] - forecast_df["baseline_demand"]
    )

    # Fill NaN in computed columns (happens when baseline is 0)
    forecast_df["demand_change_pct"] = forecast_df["demand_change_pct"].fillna(0)
    forecast_df["demand_gap_units"] = forecast_df["demand_gap_units"].fillna(0)

    return forecast_df


def save_outputs(forecast_df):
    """Save the forecasts and risk flags to CSV files."""
    # Full forecast table (all store-item combos)
    forecast_output = forecast_df[[
        "store", "item", "predicted_demand", "baseline_demand",
        "baseline_30d", "risk_flag", "demand_change_pct", "demand_gap_units",
        "lag_7", "rolling_7d_mean", "rolling_30d_mean", "trend_30d",
    ]].copy()

    forecast_output = forecast_output.sort_values(
        ["risk_flag", "demand_change_pct"],
        ascending=[True, False]
    )

    os.makedirs(os.path.dirname(FORECAST_CSV), exist_ok=True)
    forecast_output.to_csv(FORECAST_CSV, index=False)
    print(f"\n[PREDICT] Saved full forecast to {FORECAST_CSV}")

    # Risk flags only (non-normal combos)
    risk_df = forecast_output[forecast_output["risk_flag"] != "Normal"].copy()
    risk_df = risk_df.sort_values("demand_gap_units", ascending=False)
    risk_df.to_csv(RISK_CSV, index=False)
    print(f"[PREDICT] Saved risk flags to {RISK_CSV} ({len(risk_df)} flagged combos)")


def run_prediction():
    """
    Run the full prediction and risk-flagging pipeline.

    Steps:
      1. Load trained model
      2. Load latest features for each store-item
      3. Generate next-period demand forecasts
      4. Compute baseline for comparison
      5. Flag stockout and overstock risks
      6. Save results
    """
    print("=" * 60)
    print("STEP 5: Demand Prediction & Risk Flagging")
    print("=" * 60)

    # Load model
    model = load_model()

    # Load latest features
    latest_features = load_latest_features()

    # Generate forecasts
    forecast_df = generate_forecasts(model, latest_features)

    # Compute baseline
    forecast_df = compute_baseline(forecast_df)

    # Flag risks
    forecast_df = flag_risks(forecast_df)

    # Add detail columns
    forecast_df = compute_risk_details(forecast_df)

    # Save
    save_outputs(forecast_df)

    # Print top risks
    print("\n[PREDICT] Top 10 Stockout Risks (highest demand spike):")
    stockout_df = forecast_df[forecast_df["risk_flag"] == "Stockout Risk"]
    stockout_df = stockout_df.sort_values("demand_change_pct", ascending=False).head(10)
    if len(stockout_df) > 0:
        print(stockout_df[["store", "item", "predicted_demand", "baseline_demand",
                           "demand_change_pct"]].to_string(index=False))
    else:
        print("  (none found)")

    print("\n[PREDICT] Top 10 Overstock Risks (highest demand drop):")
    overstock_df = forecast_df[forecast_df["risk_flag"] == "Overstock Risk"]
    overstock_df = overstock_df.sort_values("demand_change_pct", ascending=True).head(10)
    if len(overstock_df) > 0:
        print(overstock_df[["store", "item", "predicted_demand", "baseline_demand",
                            "demand_change_pct"]].to_string(index=False))
    else:
        print("  (none found)")

    print("\n[PREDICT] Done.\n")
    return forecast_df


if __name__ == "__main__":
    run_prediction()
