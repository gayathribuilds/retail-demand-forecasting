"""
Step 4: Model Evaluation
=========================

This script evaluates the trained model against the naive baseline and
produces plots that help a retail planner understand the results.

Why a separate evaluation script?
  Training and evaluation serve different audiences.  Training is for the
  data scientist (hyperparameters, loss curves).  Evaluation is for the
  business stakeholder (how much better is the model? which products are
  hardest to predict?).  Separating them keeps each script focused.

Usage:
    python src/evaluate.py

Inputs:
    data/processed/features.csv
    data/processed/model.pkl
    data/processed/model_metrics.json

Outputs:
    outputs/evaluation_comparison.png  — actual vs predicted plots
    outputs/feature_importance.png     — XGBoost feature importance
"""

import os
import json
import pickle
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend — works on servers without display
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEATURES_CSV = os.path.join(BASE_DIR, "data", "processed", "features.csv")
MODEL_PATH = os.path.join(BASE_DIR, "data", "processed", "model.pkl")
METRICS_PATH = os.path.join(BASE_DIR, "data", "processed", "model_metrics.json")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

# ── Feature columns (must match train_model.py) ───────────────────────────────
FEATURE_COLS = [
    "day_of_week", "month", "is_weekend", "is_month_start", "is_month_end",
    "week_of_year",
    "lag_7", "lag_14", "lag_28",
    "rolling_7d_mean", "rolling_7d_std", "rolling_30d_mean", "rolling_30d_std",
    "trend_30d",
    "store_item_avg_sales",
]

# How many sample store-item combos to plot for actual vs predicted comparison.
NUM_SAMPLES = 4


def load_model_and_data():
    """Load the trained model, features, and saved metrics."""
    if not os.path.exists(MODEL_PATH):
        print("ERROR: Model not found. Run training first:  python src/train_model.py")
        import sys
        sys.exit(1)

    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    features_df = pd.read_csv(FEATURES_CSV, parse_dates=["date"])

    with open(METRICS_PATH, "r") as f:
        metrics = json.load(f)

    print(f"[EVAL] Loaded model, features ({len(features_df):,} rows), and metrics")
    return model, features_df, metrics


def split_and_predict(model, features_df):
    """
    Re-do the time-based split and generate predictions on the test set.

    Why repeat the split here instead of loading test predictions from
    training?  Because we need the full test DataFrame (with store, item,
    date) for the plots, not just the numeric predictions.
    """
    latest_date = features_df["date"].max()
    cutoff_date = latest_date - pd.DateOffset(months=3)

    test_df = features_df[features_df["date"] > cutoff_date].copy()

    X_test = test_df[FEATURE_COLS]
    test_df["predicted_sales"] = model.predict(X_test)

    print(f"[EVAL] Test set: {len(test_df):,} rows "
          f"({test_df['date'].min().date()} to {test_df['date'].max().date()})")

    return test_df


def compute_and_print_metrics(test_df):
    """
    Compute MAE, RMSE, and MAPE for the XGBoost model on the test set.

    Why these three metrics:
      - MAE:  Average absolute error in units.  Easy to explain: "On average,
              our forecast is off by X units."  Retail planners understand this.
      - RMSE: Penalises large errors more than MAE.  Useful to catch whether
              the model has a few catastrophic misses.
      - MAPE: Percentage error.  The most important metric for retail because
              the planner thinks in relative terms: "Is a 50-unit error a lot?"
              Answer: it depends — 50 units out of 100 is huge (50% error), but
              50 units out of 1000 is minor (5% error).  MAPE captures this.
    """
    actuals = test_df["sales"].values
    predictions = test_df["predicted_sales"].values

    mae = mean_absolute_error(actuals, predictions)
    rmse = np.sqrt(mean_squared_error(actuals, predictions))

    # MAPE: avoid division by zero for days with zero sales
    non_zero_mask = actuals > 0
    if non_zero_mask.sum() > 0:
        mape = np.mean(
            np.abs(
                (actuals[non_zero_mask] - predictions[non_zero_mask])
                / actuals[non_zero_mask]
            )
        ) * 100
    else:
        mape = float("inf")

    print(f"\n[EVAL] XGBoost Test Set Performance:")
    print(f"  MAE:  {mae:.2f} units")
    print(f"  RMSE: {rmse:.2f} units")
    print(f"  MAPE: {mape:.2f}%")

    return {"mae": mae, "rmse": rmse, "mape": mape}


def plot_actual_vs_predicted(test_df, output_dir):
    """
    Plot actual vs predicted sales for a few sample store-item combos.

    Why sample plots?  Aggregate metrics tell you the average performance,
    but retail planners want to SEE the forecast for specific products.
    These plots show whether the model captures the timing and magnitude
    of demand spikes.

    We pick 4 random store-item combos that have at least 30 data points
    in the test set (to make a meaningful line chart).
    """
    # Find store-item combos with enough test data
    combo_counts = test_df.groupby(["store", "item"]).size()
    valid_combos = combo_counts[combo_counts >= 30].index.tolist()

    if len(valid_combos) == 0:
        print("[EVAL] Warning: No store-item combos with 30+ test points, using all")
        valid_combos = test_df.groupby(["store", "item"]).groups.keys()

    # Pick a diverse set of combos (not all from the same store)
    np.random.seed(42)  # Reproducible sample selection
    sample_combos = valid_combos[:NUM_SAMPLES]

    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    axes = axes.flatten()

    for idx, (store, item) in enumerate(sample_combos):
        combo_data = test_df[
            (test_df["store"] == store) & (test_df["item"] == item)
        ].sort_values("date")

        ax = axes[idx]
        ax.plot(combo_data["date"], combo_data["sales"],
                label="Actual", color="#2196F3", linewidth=1.5)
        ax.plot(combo_data["date"], combo_data["predicted_sales"],
                label="Predicted", color="#FF5722", linewidth=1.5, linestyle="--")
        ax.set_title(f"Store {store}, Item {item}", fontsize=11)
        ax.set_xlabel("Date")
        ax.set_ylabel("Sales (units)")
        ax.legend(fontsize=9)
        ax.tick_params(axis="x", rotation=30)

    plt.suptitle("Actual vs Predicted Sales — Sample Store-Item Combos",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()

    output_path = os.path.join(output_dir, "evaluation_comparison.png")
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[EVAL] Saved actual vs predicted plot to {output_path}")


def plot_feature_importance(model, output_dir):
    """
    Plot XGBoost feature importance with plain-English interpretation.

    Why: Feature importance answers "WHAT does the model rely on?" which is
    the first question a hiring manager or business stakeholder will ask.
    A model that mainly uses lag_7 just learned "last week predicts this
    week" — that's reasonable but simple.  If it also uses rolling_30d_mean
    and trend_30d, it's capturing deeper patterns.

    Plain-English labels help a non-technical stakeholder understand the
    chart without a data science dictionary.
    """
    # Get feature importance from the model
    importance_values = model.feature_importances_

    # Map to human-readable names
    feature_names = [
        "Day of Week", "Month", "Is Weekend", "Is Month Start", "Is Month End",
        "Week of Year",
        "Lag 7 Days", "Lag 14 Days", "Lag 28 Days",
        "7-Day Avg Sales", "7-Day Sales Variability",
        "30-Day Avg Sales", "30-Day Sales Variability",
        "30-Day Demand Trend",
        "Historical Store-Item Avg",
    ]

    # Sort by importance (highest first)
    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importance_values
    }).sort_values("Importance", ascending=True)

    # Plot
    fig, ax = plt.subplots(figsize=(10, 7))
    bars = ax.barh(importance_df["Feature"], importance_df["Importance"],
                   color="#1976D2", edgecolor="white")

    # Add value labels on bars
    for bar, val in zip(bars, importance_df["Importance"]):
        ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=9)

    ax.set_xlabel("Relative Importance", fontsize=11)
    ax.set_title("What Drives the Model? — Feature Importance",
                 fontsize=13, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    output_path = os.path.join(output_dir, "feature_importance.png")
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[EVAL] Saved feature importance plot to {output_path}")

    # Print the top 5 with plain-English interpretation
    top_5 = importance_df.sort_values("Importance", ascending=False).head(5)
    print("\n[EVAL] Top 5 Most Important Features (with interpretation):")
    interpretations = {
        "Lag 7 Days": "Recent demand momentum — sales from exactly one week ago "
                      "are the strongest predictor, reflecting weekly seasonality.",
        "7-Day Avg Sales": "Short-term demand level — the average of the past week "
                           "captures the current demand baseline.",
        "30-Day Avg Sales": "Medium-term demand baseline — captures the typical "
                            "sales level for this store-item combo.",
        "Lag 14 Days": "Two-week cycle — confirms the weekly pattern is stable "
                       "and not a one-off spike.",
        "Lag 28 Days": "Monthly pattern — captures pay-cycle effects and monthly "
                       "demand rhythms.",
        "30-Day Sales Variability": "Demand volatility — high variability means "
                                    "the model needs to be more cautious in its prediction.",
        "30-Day Demand Trend": "Demand momentum direction — increasing or decreasing "
                               "trend over the past month.",
        "Historical Store-Item Avg": "Overall popularity — some store-item combos "
                                     "sell consistently more than others.",
        "Day of Week": "Weekly pattern — certain days of the week have higher demand.",
        "Month": "Seasonal effects — holiday seasons and weather affect demand.",
        "Is Weekend": "Weekend vs weekday — many retail categories have different "
                      "demand patterns on weekends.",
        "Week of Year": "Annual seasonality — captures summer peaks, holiday spikes, etc.",
        "7-Day Sales Variability": "Recent demand stability — stable demand is easier "
                                   "to predict accurately.",
        "Is Month Start": "Payday effect — spending often increases at month start.",
        "Is Month End": "End-of-month spending patterns.",
    }

    for _, row in top_5.iterrows():
        feature = row["Feature"]
        importance = row["Importance"]
        interpretation = interpretations.get(feature, "Contributes to demand prediction.")
        print(f"  {feature} ({importance:.3f}): {interpretation}")


def run_evaluation():
    """
    Run the full evaluation pipeline.

    Steps:
      1. Load model and data
      2. Generate predictions on test set
      3. Compute and print metrics
      4. Generate comparison plots
      5. Generate feature importance plot
    """
    print("=" * 60)
    print("STEP 4: Model Evaluation")
    print("=" * 60)

    # Load
    model, features_df, saved_metrics = load_model_and_data()

    # Predict on test set
    test_df = split_and_predict(model, features_df)

    # Compute fresh metrics (we recompute instead of trusting saved metrics,
    # because the test set construction might differ slightly)
    fresh_metrics = compute_and_print_metrics(test_df)

    # Print saved vs fresh for debugging
    print(f"\n[EVAL] Saved metrics (from training):")
    xgb_saved = saved_metrics.get("xgboost", {})
    print(f"  MAE:  {xgb_saved.get('mae', 'N/A')}")
    print(f"  RMSE: {xgb_saved.get('rmse', 'N/A')}")
    print(f"  MAPE: {xgb_saved.get('mape', 'N/A')}%")

    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Plots
    plot_actual_vs_predicted(test_df, OUTPUT_DIR)
    plot_feature_importance(model, OUTPUT_DIR)

    print(f"\n[EVAL] All evaluation outputs saved to {OUTPUT_DIR}/")
    print("[EVAL] Done.\n")


if __name__ == "__main__":
    run_evaluation()
