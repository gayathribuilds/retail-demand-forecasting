"""
Data Download Utility
=====================
Downloads the "Store Item Demand Forecasting Challenge" dataset from Kaggle.

How to use:
    1. Install kaggle CLI:  pip install kaggle
    2. Set up credentials:  Place your kaggle.json in ~/.kaggle/
       (Get it from: https://www.kaggle.com/settings → API → Create New Token)
    3. Run:  python data/download.py

The dataset contains daily sales for 50 items across 10 stores over 5 years.
Source: https://www.kaggle.com/c/forecasting-using-tsv-50-items-daily-sales

If Kaggle CLI is not configured, the script prints manual download instructions.
"""

import os
import sys
import subprocess
import shutil

# Paths
RAW_DATA_DIR = os.path.join(os.path.dirname(__file__), "raw")
TRAIN_CSV = os.path.join(RAW_DATA_DIR, "train.csv")
TEST_CSV = os.path.join(RAW_DATA_DIR, "test.csv")

# Kaggle competition name
KAGGLE_COMPETITION = "forecasting-using-tsv-50-items-daily-sales"


def check_if_data_exists():
    """Check if the raw data files already exist."""
    if os.path.exists(TRAIN_CSV):
        print(f"[OK] Found existing train.csv at {TRAIN_CSV}")
        return True
    return False


def download_via_kaggle_cli():
    """
    Attempt to download using the Kaggle CLI.
    Returns True if successful, False otherwise.
    """
    print("Attempting download via Kaggle CLI...")
    try:
        # Download competition data to a temp directory
        temp_dir = os.path.join(os.path.dirname(__file__), "_temp_download")
        os.makedirs(temp_dir, exist_ok=True)

        result = subprocess.run(
            ["kaggle", "competitions", "download", "-c", KAGGLE_COMPETITION,
             "-p", temp_dir],
            capture_output=True,
            text=True,
            timeout=120
        )

        if result.returncode != 0:
            print(f"Kaggle CLI error: {result.stderr}")
            return False

        # Unzip files
        import zipfile
        zip_files = [f for f in os.listdir(temp_dir) if f.endswith('.zip')]
        for zf in zip_files:
            zip_path = os.path.join(temp_dir, zf)
            with zipfile.ZipFile(zip_path, 'r') as z:
                z.extractall(RAW_DATA_DIR)

        # Move files from temp to raw directory
        for fname in os.listdir(temp_dir):
            src = os.path.join(temp_dir, fname)
            dst = os.path.join(RAW_DATA_DIR, fname)
            if os.path.isfile(src) and not fname.endswith('.zip'):
                shutil.move(src, dst)

        # Cleanup
        shutil.rmtree(temp_dir, ignore_errors=True)
        return os.path.exists(TRAIN_CSV)

    except FileNotFoundError:
        print("Kaggle CLI not found.")
        return False
    except subprocess.TimeoutExpired:
        print("Download timed out.")
        return False
    except Exception as e:
        print(f"Download failed: {e}")
        return False


def print_manual_instructions():
    """Print instructions for manual download."""
    print("\n" + "=" * 70)
    print("MANUAL DOWNLOAD INSTRUCTIONS")
    print("=" * 70)
    print(f"""
1. Go to: https://www.kaggle.com/c/forecasting-using-tsv-50-items-daily-sales/data
2. Download 'train.csv' (and optionally 'test.csv')
3. Place the file(s) in: {RAW_DATA_DIR}/

The dataset has these columns:
  - date   : Sales date (format: YYYY-MM-DD or MM/DD/YYYY)
  - store  : Store ID (1-10)
  - item   : Item ID (1-50)
  - sales  : Number of units sold that day

Once downloaded, you can run the full pipeline:
  python src/etl.py
  python src/feature_engineering.py
  python src/train_model.py
  python src/evaluate.py
  python src/predict.py
  streamlit run app/dashboard.py
""")


def main():
    """Main entry point for the download script."""
    os.makedirs(RAW_DATA_DIR, exist_ok=True)

    if check_if_data_exists():
        print("Data already exists. Skipping download.")
        return

    success = download_via_kaggle_cli()
    if success:
        print(f"\n[OK] Successfully downloaded data to {RAW_DATA_DIR}/")
    else:
        print_manual_instructions()
        sys.exit(1)


if __name__ == "__main__":
    main()
