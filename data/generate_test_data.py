"""
Test Data Generator — Generates realistic retail sales data matching
the Kaggle "Store Item Demand Forecasting Challenge" format.

IMPORTANT: This script exists ONLY for pipeline testing when the real
Kaggle dataset is not available.  For the actual project, download the
real dataset from:
  https://www.kaggle.com/c/forecasting-using-tsv-50-items-daily-sales/data

The generated data includes:
  - 10 stores, 50 items, ~5 years of daily data (2013-2017)
  - Realistic weekly seasonality (weekend spikes)
  - Monthly trends (summer peak, holiday effects)
  - Store-item variation (some combos sell much more than others)
  - Random noise to simulate real-world variability

Output: data/raw/train.csv (same format as the Kaggle dataset)
"""

import os
import numpy as np
import pandas as pd

# ── Configuration ──────────────────────────────────────────────────────────────
np.random.seed(42)

NUM_STORES = 10
NUM_ITEMS = 50
DATE_START = "2013-01-01"
DATE_END = "2017-12-31"

# Base sales level — average daily sales for a "typical" store-item combo
BASE_SALES = 30

# Output path
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "raw")
OUTPUT_CSV = os.path.join(OUTPUT_DIR, "train.csv")


def generate_store_effects():
    """
    Generate store-level multipliers.
    Some stores are busier (urban locations) than others (suburban).
    """
    # Store effects: ranges from 0.6 (quiet store) to 1.5 (busy store)
    store_ids = np.arange(1, NUM_STORES + 1)
    store_effects = np.random.uniform(0.6, 1.5, NUM_STORES)
    return dict(zip(store_ids, store_effects))


def generate_item_effects():
    """
    Generate item-level multipliers.
    Some items sell much more than others (popular products vs niche items).
    """
    item_ids = np.arange(1, NUM_ITEMS + 1)
    item_effects = np.random.lognormal(0, 0.4, NUM_ITEMS)
    # Clip to reasonable range
    item_effects = np.clip(item_effects, 0.2, 3.0)
    return dict(zip(item_ids, item_effects))


def day_of_week_effect(day_of_week):
    """
    Weekend effect: sales are higher on Saturdays and Sundays.
    Monday is typically the lowest day.
    """
    effects = {
        0: 0.85,  # Monday — lowest
        1: 0.90,  # Tuesday
        2: 0.92,  # Wednesday
        3: 0.95,  # Thursday
        4: 1.10,  # Friday — people shop for the weekend
        5: 1.25,  # Saturday — peak
        6: 1.15,  # Sunday — high but slightly less than Saturday
    }
    return effects.get(day_of_week, 1.0)


def month_effect(month):
    """
    Seasonal effect: higher in summer and holiday season.
    """
    effects = {
        1: 0.85,   # January — post-holiday dip
        2: 0.82,   # February — slowest
        3: 0.90,   # March — picking up
        4: 0.95,   # April — spring
        5: 1.00,   # May — normal
        6: 1.10,   # June — summer starts
        7: 1.15,   # July — peak summer
        8: 1.10,   # August — still summer
        9: 0.95,   # September — back to school
        10: 1.00,  # October — normal
        11: 1.20,  # November — holiday shopping begins
        12: 1.25,  # December — holiday peak
    }
    return effects.get(month, 1.0)


def generate_dataset():
    """
    Generate the full dataset row by row.

    For each (store, item, date) combination, the sales value is:
      base × store_effect × item_effect × day_of_week_effect × month_effect + noise
    """
    print("[DATA GEN] Generating realistic retail sales data...")
    print(f"  Stores: {NUM_STORES}, Items: {NUM_ITEMS}")
    print(f"  Date range: {DATE_START} to {DATE_END}")

    store_effects = generate_store_effects()
    item_effects = generate_item_effects()

    # Generate all dates
    dates = pd.date_range(start=DATE_START, end=DATE_END, freq="D")
    print(f"  Total dates: {len(dates)}")

    # Build the dataset
    rows = []
    for store_id in range(1, NUM_STORES + 1):
        for item_id in range(1, NUM_ITEMS + 1):
            s_effect = store_effects[store_id]
            i_effect = item_effects[item_id]

            for date in dates:
                # Base sales with all effects applied
                dow_effect = day_of_week_effect(date.dayofweek)
                m_effect = month_effect(date.month)

                # Compute expected sales
                expected = BASE_SALES * s_effect * i_effect * dow_effect * m_effect

                # Add random noise (Poisson-like variation)
                noise = np.random.normal(0, expected * 0.15)
                sales = max(0, int(round(expected + noise)))

                rows.append({
                    "date": date.strftime("%Y-%m-%d"),
                    "store": store_id,
                    "item": item_id,
                    "sales": sales,
                })

    # Create DataFrame
    df = pd.DataFrame(rows)
    print(f"  Generated {len(df):,} rows")
    print(f"  Sales range: {df['sales'].min()} to {df['sales'].max()}")
    print(f"  Average sales: {df['sales'].mean():.1f}")

    return df


def save_dataset(dataframe):
    """Save the generated dataset to the raw data directory."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    dataframe.to_csv(OUTPUT_CSV, index=False)
    print(f"\n[DATA GEN] Saved dataset to {OUTPUT_CSV}")
    print(f"[DATA GEN] File size: {os.path.getsize(OUTPUT_CSV) / 1024 / 1024:.1f} MB")


def main():
    """Generate and save the test dataset."""
    print("=" * 60)
    print("TEST DATA GENERATOR (for pipeline verification only)")
    print("=" * 60)
    print("NOTE: For production use, download the real Kaggle dataset.")
    print("      See README.md for download instructions.\n")

    df = generate_dataset()
    save_dataset(df)

    print("\n[DATA GEN] Done. You can now run the pipeline:")
    print("  python src/etl.py")
    print("  python src/feature_engineering.py")
    print("  python src/train_model.py")
    print("  python src/evaluate.py")
    print("  python src/predict.py")


if __name__ == "__main__":
    main()
