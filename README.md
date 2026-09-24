# Retail Demand Forecasting and Inventory Risk Detection

An end-to-end Python demo that estimates daily sales for each store and item, compares the estimate with recent demand, and presents inventory risk flags in a Streamlit dashboard.

> **Data provenance:** The saved results were produced from **synthetic sales data** made by `data/generate_test_data.py` (10 stores, 50 items, 2013–2017). `data/download.py` offers a separate way to obtain the Kaggle Store Item Demand Forecasting Challenge dataset. Do not present the demo metrics as validation on real sales.

## How it works

```mermaid
flowchart LR
    A[Sales CSV] --> B[ETL and cleaning]
    B --> C[Calendar, lag, rolling and trend features]
    C --> D[XGBoost training and time-based evaluation]
    D --> E[Saved model and metrics]
    C --> F[Latest feature row per store-item]
    E --> G[Prediction and risk rules]
    F --> G
    G --> H[Forecast and risk CSVs]
    H --> I[Streamlit dashboard]
    B --> I
    E --> I
```

1. `src/etl.py` standardizes and validates `data/raw/train.csv`, then saves `data/processed/clean_sales.csv`.
2. `src/feature_engineering.py` adds 15 inputs: calendar fields, sales lags, rolling averages and variability, a trend, and each store-item's historical average.
3. `src/train_model.py` uses a time split: the last three months are held out. It compares four XGBoost settings with a seven-day lag baseline, then saves `model.pkl` and `model_metrics.json`.
4. `src/evaluate.py` generates an actual-versus-predicted chart and a feature-importance chart.
5. `src/predict.py` scores the **latest existing feature row** for each store-item and compares its prediction with the seven-day rolling average. It writes `forecasts.csv` and `risk_flags.csv`.
6. `app/dashboard.py` shows model metrics, sales history, risk counts, flagged items, and suggested planning actions.

The rule is **Stockout Risk** when predicted demand is strictly greater than 125% of the seven-day average, **Overstock Risk** when it is strictly less than 75%, and **Normal** otherwise. These are demand-change signals: the code does not read actual inventory or produce a separate future-dated feature row.

## Quick start

Use Python 3.10 or newer and run these commands from the repository root:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python data/generate_test_data.py
python src/etl.py
python src/feature_engineering.py
python src/train_model.py
python src/evaluate.py
python src/predict.py
streamlit run app/dashboard.py
```

To use Kaggle data instead, obtain `train.csv` with `python data/download.py` after configuring the Kaggle CLI, or place the competition's `train.csv` in `data/raw/`, then start at the ETL step. The notebook `notebooks/01_eda.ipynb` is optional exploration and does not feed the pipeline.

## Example results

The saved synthetic-data run reported the following held-out errors:

| Model | MAE | RMSE | MAPE |
| --- | ---: | ---: | ---: |
| Seven-day lag baseline | 6.14 | 8.58 | 17.75% |
| XGBoost | 4.29 | 6.00 | 12.80% |

The run produced 500 store-item predictions and 24 risk flags. The charts in `outputs/` illustrate the result. These figures demonstrate the pipeline and should be re-measured with real data before making inventory decisions.

## Repository map

| Path | Role |
| --- | --- |
| `data/download.py`, `data/generate_test_data.py` | Real-data download option and synthetic-data generator |
| `src/etl.py`, `src/feature_engineering.py` | Data preparation |
| `src/train_model.py`, `src/evaluate.py`, `src/predict.py` | Training, evaluation, and scoring |
| `app/dashboard.py` | Streamlit interface |
| `notebooks/01_eda.ipynb` | Exploratory analysis |
| `outputs/` | Example evaluation charts |
| `STUDY_GUIDE_project1_retail_forecasting.md` | Detailed concepts and code walkthrough |

Raw data, processed tables, and the serialized model are generated locally and excluded from Git because the feature table exceeds GitHub's single-file size limit. The checked-in `.gitkeep` files preserve their directory structure.
