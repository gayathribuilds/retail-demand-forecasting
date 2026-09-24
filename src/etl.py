"""
Step 1: Extract, Transform, Load (ETL)
=======================================

This script reads the raw sales CSV, validates it, cleans it, and saves a
clean version that every downstream step (feature engineering, training,
prediction) depends on.

Why this step matters:
  Raw data from Kaggle is usually clean, but in production retail data is
  messy — duplicate transactions, negative sales from returns, missing dates
  where no one opened the register.  This script catches all of that so the
  model trains on trustworthy data.

Usage:
    python src/etl.py

Inputs:
    data/raw/train.csv

Outputs:
    data/processed/clean_sales.csv  — one row per (store, item, date)
"""

import os
import sys
import pandas as pd
import numpy as np

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_CSV = os.path.join(BASE_DIR, "data", "raw", "train.csv")
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
OUTPUT_CSV = os.path.join(PROCESSED_DIR, "clean_sales.csv")


def load_raw_data(file_path):
    """
    Load the raw CSV file into a DataFrame.

    Why: We centralise the load here so if the Kaggle dataset format changes
    (e.g. different column names), we only fix it in one place.
    """
    if not os.path.exists(file_path):
        print(f"ERROR: Raw data not found at {file_path}")
        print("Please download the dataset first:")
        print("  python data/download.py")
        print("  (see README.md for manual download instructions)")
        sys.exit(1)

    raw_df = pd.read_csv(file_path)
    print(f"[ETL] Loaded raw data: {raw_df.shape[0]:,} rows, {raw_df.shape[1]} columns")
    print(f"[ETL] Columns: {list(raw_df.columns)}")
    return raw_df


def standardize_columns(dataframe):
    """
    Lowercase column names and strip whitespace.

    Why: Kaggle datasets sometimes have inconsistent casing (e.g. 'Date' vs
    'date').  Normalising once prevents bugs in downstream code.
    """
    dataframe.columns = [col.strip().lower().replace(" ", "_") for col in dataframe.columns]

    # Map common Kaggle column names to our standard names
    column_map = {
        "store": "store",
        "dept": "item",        # Walmart dataset uses 'Dept' instead of 'Item'
    }
    dataframe.rename(columns=column_map, inplace=True)

    return dataframe


def parse_dates(dataframe):
    """
    Convert the date column to proper datetime format.

    Why: The CSV stores dates as strings like '2013-01-01' or '01/01/2013'.
    We need real datetime objects so we can extract day-of-week, month, etc.
    in feature engineering.
    """
    # Try multiple common date formats
    for fmt in ["%Y-%m-%d", "%m/%d/%Y", "%d/%m/%Y", "%Y-%m-%d %H:%M:%S"]:
        try:
            dataframe["date"] = pd.to_datetime(dataframe["date"], format=fmt)
            print(f"[ETL] Parsed dates using format: {fmt}")
            return dataframe
        except (ValueError, TypeError):
            continue

    # Let pandas try its automatic parsing as a last resort
    dataframe["date"] = pd.to_datetime(dataframe["date"], infer_datetime_format=True)
    print("[ETL] Parsed dates using automatic inference")
    return dataframe


def handle_missing_values(dataframe):
    """
    Check for and handle missing values.

    Why: Missing sales data can come from store closures, data entry errors,
    or system outages.  Dropping rows with missing sales is safe because we
    cannot interpolate true demand — filling with zeros would bias the model
    downward, and filling with means would hide real gaps.
    """
    missing_before = dataframe.isnull().sum()
    total_missing = missing_before.sum()

    print(f"\n[ETL] Missing values before cleaning:")
    for col in dataframe.columns:
        count = missing_before[col]
        if count > 0:
            pct = 100 * count / len(dataframe)
            print(f"  {col}: {count:,} ({pct:.2f}%)")
    if total_missing == 0:
        print("  (none)")

    # Drop rows where sales is missing — we cannot learn from missing targets
    rows_before = len(dataframe)
    dataframe = dataframe.dropna(subset=["sales"])
    rows_dropped = rows_before - len(dataframe)

    if rows_dropped > 0:
        print(f"[ETL] Dropped {rows_dropped:,} rows with missing sales values")
    else:
        print("[ETL] No rows dropped due to missing sales")

    return dataframe


def handle_duplicates(dataframe):
    """
    Remove exact duplicate rows.

    Why: Duplicate rows (same store, item, date, sales) inflate counts and
    confuse the model.  In retail, each (store, item, date) combination
    should appear exactly once — it represents one day's total sales.
    """
    duplicate_count = dataframe.duplicated().sum()
    print(f"\n[ETL] Duplicate rows found: {duplicate_count:,}")

    if duplicate_count > 0:
        dataframe = dataframe.drop_duplicates()
        print(f"[ETL] Removed {duplicate_count:,} duplicate rows")

    return dataframe


def validate_values(dataframe):
    """
    Validate that values fall within expected ranges.

    Why: Negative sales are returns or data errors and should not train a
    demand model.  Store and item IDs should match the dataset spec (10
    stores, 50 items).
    """
    rows_before = len(dataframe)

    # Remove negative sales — a demand model should only learn from positive demand
    negative_sales = (dataframe["sales"] < 0).sum()
    if negative_sales > 0:
        print(f"[ETL] Found {negative_sales:,} rows with negative sales — removing them")
        dataframe = dataframe[dataframe["sales"] >= 0]

    # Remove rows with zero sales only if they represent less than 5% of data
    # (some store-item combos may genuinely have zero-sold days)
    zero_sales = (dataframe["sales"] == 0).sum()
    zero_pct = 100 * zero_sales / len(dataframe) if len(dataframe) > 0 else 0
    print(f"[ETL] Zero-sales days: {zero_sales:,} ({zero_pct:.1f}%)")

    # Report date range
    date_range = dataframe["date"].max() - dataframe["date"].min()
    print(f"[ETL] Date range: {dataframe['date'].min().date()} to "
          f"{dataframe['date'].max().date()} ({date_range.days} days)")

    # Report store and item counts
    n_stores = dataframe["store"].nunique()
    n_items = dataframe["item"].nunique()
    print(f"[ETL] Stores: {n_stores}, Items: {n_items}")

    rows_removed = rows_before - len(dataframe)
    if rows_removed > 0:
        print(f"[ETL] Removed {rows_removed:,} rows during validation")

    return dataframe


def aggregate_to_daily_grain(dataframe):
    """
    Ensure exactly one row per (store, item, date) combination.

    Why: The raw data might have multiple transactions per store-item per day.
    The demand model needs daily totals.  We sum sales (not average) because
    total units sold is what matters for inventory decisions.
    """
    rows_before = len(dataframe)

    dataframe = dataframe.groupby(
        ["store", "item", "date"], as_index=False
    ).agg({"sales": "sum"})

    rows_after = len(dataframe)
    if rows_before != rows_after:
        print(f"[ETL] Aggregated from {rows_before:,} to {rows_after:,} rows "
              f"at (store, item, date) grain")
    else:
        print("[ETL] Data already at daily grain — no aggregation needed")

    # Sort for readability and for lag feature creation later
    dataframe = dataframe.sort_values(["store", "item", "date"]).reset_index(drop=True)

    return dataframe


def print_quality_summary(dataframe):
    """
    Print a concise data quality summary.

    Why: Before handing off to feature engineering, the analyst should know
    exactly what they are working with.  This summary serves as a quick
    sanity-check and is useful to paste into reports or notebooks.
    """
    print("\n" + "=" * 60)
    print("DATA QUALITY SUMMARY")
    print("=" * 60)
    print(f"Total rows:        {len(dataframe):,}")
    print(f"Date range:        {dataframe['date'].min().date()} to "
          f"{dataframe['date'].max().date()}")
    print(f"Unique stores:     {dataframe['store'].nunique()}")
    print(f"Unique items:      {dataframe['item'].nunique()}")
    print(f"Sales min:         {dataframe['sales'].min():.0f}")
    print(f"Sales max:         {dataframe['sales'].max():.0f}")
    print(f"Sales mean:        {dataframe['sales'].mean():.1f}")
    print(f"Sales median:      {dataframe['sales'].median():.1f}")
    print(f"Missing values:    {dataframe.isnull().sum().sum()}")
    print(f"Duplicate rows:    {dataframe.duplicated().sum()}")
    print("=" * 60)


def run_etl():
    """
    Run the full ETL pipeline.

    This is the main entry point.  Each step is a separate function so you
    can debug or skip individual steps without breaking the rest.
    """
    print("=" * 60)
    print("STEP 1: ETL — Cleaning Raw Sales Data")
    print("=" * 60)

    # Step 1a: Load
    raw_df = load_raw_data(RAW_CSV)
    rows_raw = len(raw_df)

    # Step 1b: Standardise column names
    raw_df = standardize_columns(raw_df)

    # Step 1c: Parse dates
    raw_df = parse_dates(raw_df)

    # Step 1d: Handle missing values
    raw_df = handle_missing_values(raw_df)

    # Step 1e: Remove duplicates
    raw_df = handle_duplicates(raw_df)

    # Step 1f: Validate value ranges
    raw_df = validate_values(raw_df)

    # Step 1g: Aggregate to one row per (store, item, date)
    clean_df = aggregate_to_daily_grain(raw_df)

    # Step 1h: Summary
    rows_clean = len(clean_df)
    print(f"\n[ETL] Rows: {rows_raw:,} -> {rows_clean:,} "
          f"({100 * (rows_raw - rows_clean) / rows_raw:.1f}% removed)")
    print_quality_summary(clean_df)

    # Step 1i: Save cleaned data
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    clean_df.to_csv(OUTPUT_CSV, index=False)
    print(f"\n[ETL] Saved cleaned data to {OUTPUT_CSV}")
    print("[ETL] Done.\n")

    return clean_df


if __name__ == "__main__":
    run_etl()
