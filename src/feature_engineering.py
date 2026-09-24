"""
Step 2: Feature Engineering
============================

This script takes the cleaned daily sales data and creates the features that
the forecasting model will learn from.  Every feature here maps to something
a retail planner would actually reason about.

Why this step matters:
  A raw (store, item, date, sales) table gives a model almost nothing to
  learn from.  We need to encode patterns like "sales spike on weekends" and
  "this item sold 200 units last week" into numeric columns so XGBoost can
  find them.

Usage:
    python src/feature_engineering.py

Inputs:
    data/processed/clean_sales.csv

Outputs:
    data/processed/features.csv
"""

import os
import pandas as pd
import numpy as np

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLEAN_CSV = os.path.join(BASE_DIR, "data", "processed", "clean_sales.csv")
OUTPUT_CSV = os.path.join(BASE_DIR, "data", "processed", "features.csv")

# ── Feature Parameters (named constants, not magic numbers) ────────────────────

# Lag windows: how many days back to look for past sales.
# Why these specific numbers:
#   7  = exactly one week ago (captures weekly seasonality)
#   14 = two weeks ago (confirms the weekly pattern is stable)
#   28 = four weeks ago (captures monthly patterns, e.g. pay-cycle effects)
LAG_DAYS = [7, 14, 28]

# Rolling window sizes.
# Why these specific numbers:
#   7  = one-week moving average (short-term demand level)
#  30  = one-month moving average (medium-term baseline demand)
ROLLING_WINDOWS = [7, 30]

# Trend window: number of days to compute a linear trend slope over.
# Why 30 days: long enough to see direction, short enough to be responsive.
TREND_WINDOW = 30

# Minimum number of historical days required to compute lag/rolling features.
# Why 28: we need at least 28 days of history to compute the 28-day lag.
MIN_HISTORY_DAYS = 28


def load_clean_sales(file_path):
    """
    Load the cleaned sales data from Step 1.

    Why: Same data, one entry point — if the cleaning logic changes, this
    function picks it up automatically.
    """
    if not os.path.exists(file_path):
        print(f"ERROR: Clean data not found at {file_path}")
        print("Run the ETL step first:  python src/etl.py")
        import sys
        sys.exit(1)

    df = pd.read_csv(file_path, parse_dates=["date"])
    print(f"[FE] Loaded clean sales: {df.shape[0]:,} rows")
    return df


def add_calendar_features(dataframe):
    """
    Extract calendar-based features from the date column.

    Why these features matter for retail:
      - Day of week:  Saturdays and Sundays have different demand patterns.
      - Month:        Holiday seasons (Nov-Dec) drive spikes in many categories.
      - Is weekend:   A simple binary flag helps the model separate weekday vs
                      weekend demand without learning the mapping from day number.
      - Month start/end: Paydays and rent cycles affect spending.
      - Week of year: Captures seasonal trends (summer vs winter).
    """
    dataframe["day_of_week"] = dataframe["date"].dt.dayofweek       # 0=Mon, 6=Sun
    dataframe["month"] = dataframe["date"].dt.month
    dataframe["is_weekend"] = (dataframe["day_of_week"] >= 5).astype(int)
    dataframe["is_month_start"] = dataframe["date"].dt.is_month_start.astype(int)
    dataframe["is_month_end"] = dataframe["date"].dt.is_month_end.astype(int)
    dataframe["week_of_year"] = dataframe["date"].dt.isocalendar().week.astype(int)

    print("[FE] Added calendar features: day_of_week, month, is_weekend, "
          "is_month_start, is_month_end, week_of_year")
    return dataframe


def add_lag_features(dataframe):
    """
    Add lag features: sales from N days ago for each store-item pair.

    Why lag features:
      The single best predictor of tomorrow's sales is often today's sales
      (or last week's sales).  Lags give the model a window into recent
      demand history.

    WHY SHIFT BY 1 (critical — common interview question):
      When we compute lag_7 for a row dated June 8, we want the sales value
      from June 1 (7 days ago).  Without a shift, the lag column could
      accidentally reference the current day's sales, which is the TARGET
      we are trying to predict — that would be data leakage.

      The .groupby().shift() pattern ensures:
        1. We only look within the same store-item (no cross-contamination).
        2. We shift by 1 position so lag_7 gives us the value from 7 rows
           (= 7 days, since data is daily) ago, not from the current row.

    Interview note: Explain that lag features assume the data is sorted by
    date and has one row per day.  If there are gaps, the shift will pull
    the wrong day's value — which is why Step 1 aggregated to daily grain.
    """
    for lag_days in LAG_DAYS:
        col_name = f"lag_{lag_days}"
        dataframe[col_name] = dataframe.groupby(["store", "item"])["sales"].shift(lag_days)
        print(f"[FE]   Created {col_name} (sales from {lag_days} days ago)")

    print("[FE] Added lag features for windows:", LAG_DAYS)
    return dataframe


def add_rolling_features(dataframe):
    """
    Add rolling window statistics: mean and standard deviation.

    Why rolling features:
      Lag gives you a single point in time; rolling windows give you a
      summary of recent demand levels and volatility.  A high std means
      demand is unpredictable — the model can use that to be cautious.

    WHY SHIFT(1) (same data-leakage prevention as lag features):
      The 7-day rolling mean for June 8 should use sales from June 1-7,
      NOT including June 8 itself.  Without shift(1), the rolling window
      would include the current row's sales (the target), which is leakage.

      .groupby(["store", "item"])["sales"].shift(1).rolling(7).mean()
      This chain:
        1. shift(1) moves the sales column forward by one day
        2. rolling(7) then looks at the 7 values ending at yesterday
        3. mean() collapses them into one number

      The result is: "average daily sales over the past 7 days, not
      including today."
    """
    # Shift sales first, then compute rolling — avoids including current day
    shifted_sales = dataframe.groupby(["store", "item"])["sales"].shift(1)

    for window in ROLLING_WINDOWS:
        mean_col = f"rolling_{window}d_mean"
        std_col = f"rolling_{window}d_std"

        dataframe[mean_col] = (
            shifted_sales
            .groupby([dataframe["store"], dataframe["item"]])
            .transform(lambda x: x.rolling(window, min_periods=1).mean())
        )
        dataframe[std_col] = (
            shifted_sales
            .groupby([dataframe["store"], dataframe["item"]])
            .transform(lambda x: x.rolling(window, min_periods=1).std())
        )

        print(f"[FE]   Created {mean_col} and {std_col}")

    print("[FE] Added rolling features for windows:", ROLLING_WINDOWS)
    return dataframe


def compute_linear_trend(sales_series):
    """
    Compute the slope of a simple linear regression over a window of sales.

    Why: The slope tells us whether demand is increasing, decreasing, or flat.
    A positive slope means demand is trending up — useful for predicting
    stockout risk.  A negative slope suggests declining demand.

    We use np.polyfit (degree 1) for a straight line.  This is intentionally
    simple — complex trend models would be overkill for a 30-day window.
    """
    # Remove NaN values before fitting
    clean_values = sales_series.dropna()

    if len(clean_values) < 2:
        # Not enough data to compute a trend — return 0 (flat)
        return 0.0

    x = np.arange(len(clean_values))
    slope, _ = np.polyfit(x, clean_values.values, 1)
    return slope


def add_trend_features(dataframe):
    """
    Add a linear trend slope feature computed over the last 30 days.

    Why: The trend captures momentum.  If a product's demand has been
    steadily increasing over the past month, the model should account for
    that when forecasting the next period.

    Implementation: We compute the slope of a best-fit line through the
    last 30 days of sales (after shifting to avoid leakage).  This is a
    per-store-item computation.
    """
    # Shift sales to avoid leakage, then compute rolling trend
    dataframe["trend_30d"] = (
        dataframe.groupby(["store", "item"])["sales"]
        .shift(1)  # avoid leakage
        .groupby([dataframe["store"], dataframe["item"]])
        .transform(
            lambda x: x.rolling(TREND_WINDOW, min_periods=2).apply(
                compute_linear_trend, raw=False
            )
        )
    )

    print(f"[FE] Added trend_30d (linear slope over last {TREND_WINDOW} days)")
    return dataframe


def add_store_item_features(dataframe):
    """
    Add store-item level features: historical average sales.

    Why: Some store-item combinations sell consistently more than others.
    A high-volume store-item pair (like Store 1, Item 1 in a busy urban
    location) should have a different baseline than a low-volume pair.

    Implementation: We compute a cumulative mean — for each row, the average
    of all PREVIOUS sales for that store-item (not including the current day
    to avoid leakage).
    """
    # Cumulative mean up to (but not including) the current row
    # This gives us: "what is the average historical sales for this combo?"
    dataframe["store_item_avg_sales"] = (
        dataframe.groupby(["store", "item"])["sales"]
        .transform(lambda x: x.shift(1).expanding().mean())
    )

    print("[FE] Added store_item_avg_sales (cumulative historical average)")
    return dataframe


def drop_rows_with_insufficient_history(dataframe):
    """
    Drop the first N rows per store-item that don't have enough history.

    Why: The lag and rolling features need a minimum amount of past data.
    The first 28 rows per store-item will have NaN values in the lag_28
    column and incomplete rolling windows.  Training on these would teach
    the model to rely on NaN patterns, which don't exist at inference time.

    We keep rows where at least the core features (lag_7 and rolling_7d_mean)
    are available, which requires ~30 days of history.
    """
    rows_before = len(dataframe)

    # Require lag_7 and rolling_7d_mean to be non-null (the most basic features)
    required_cols = ["lag_7", "rolling_7d_mean"]
    dataframe = dataframe.dropna(subset=required_cols)

    rows_after = len(dataframe)
    dropped = rows_before - rows_after
    pct = 100 * dropped / rows_before if rows_before > 0 else 0
    print(f"[FE] Dropped {dropped:,} rows ({pct:.1f}%) with insufficient history")

    return dataframe


def print_feature_summary(dataframe):
    """
    Print a summary of all features created.

    Why: Before saving, we want a quick overview so the analyst can verify
    that the feature table has the expected shape and no unexpected NaNs.
    """
    print("\n" + "=" * 60)
    print("FEATURE TABLE SUMMARY")
    print("=" * 60)
    print(f"Shape:             {dataframe.shape[0]:,} rows × {dataframe.shape[1]} cols")
    print(f"Columns:           {list(dataframe.columns)}")
    print(f"NaN counts:")
    for col in dataframe.columns:
        nan_count = dataframe[col].isnull().sum()
        if nan_count > 0:
            pct = 100 * nan_count / len(dataframe)
            print(f"  {col}: {nan_count:,} ({pct:.2f}%)")
    print("=" * 60)


def run_feature_engineering():
    """
    Run the full feature engineering pipeline.

    Each step is a separate function.  This makes it easy to:
      - Debug a single feature without re-running everything
      - Add new features by writing one more function and calling it here
      - Explain the pipeline step by step in an interview
    """
    print("=" * 60)
    print("STEP 2: Feature Engineering")
    print("=" * 60)

    # Step 2a: Load cleaned data
    df = load_clean_sales(CLEAN_CSV)

    # Step 2b: Calendar features (from the date column, no shift needed)
    df = add_calendar_features(df)

    # Step 2c: Lag features (shifted to prevent data leakage)
    df = add_lag_features(df)

    # Step 2d: Rolling features (shifted to prevent data leakage)
    df = add_rolling_features(df)

    # Step 2e: Trend feature (shifted to prevent data leakage)
    df = add_trend_features(df)

    # Step 2f: Store-item level features (cumulative, shifted)
    df = add_store_item_features(df)

    # Step 2g: Drop rows that don't have enough history
    df = drop_rows_with_insufficient_history(df)

    # Step 2h: Summary
    print_feature_summary(df)

    # Step 2i: Save
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\n[FE] Saved features to {OUTPUT_CSV}")
    print("[FE] Done.\n")

    return df


if __name__ == "__main__":
    run_feature_engineering()
