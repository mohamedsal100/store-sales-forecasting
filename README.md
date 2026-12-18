# Store Sales Forecasting

Forecasting daily sales for Favorita stores in Ecuador (Kaggle: Store Sales - Time Series Forecasting).

## Structure

| Path | Contents |
|---|---|
| `data/raw/` | Original CSV files. Never edited. Not tracked by git. |
| `data/processed/` | Data produced by the code. |
| `app/data/` | Small data files for the Streamlit app. |
| `notebooks/` | Exploration and learning, numbered in order. |
| `src/` | Reusable code moved out of the notebooks. |
| `reports/figures/` | Saved charts. |

## Approach

- **Task:** forecast the next 16 days of sales for each of the 1,782 series (54 stores x 33 product families).
- **Validation:** the last 16 days of the training data are held out (31 Jul to 15 Aug 2017), the same length as the real forecast period. The split is by time, never random.
- **Metric:** RMSLE (the competition metric). The model is trained on `log1p(sales)`.
- **Features (final):** lags of 16, 21, 28 and 35 days, rolling means (7 and 28 days), day of week, promotions, store and family. Every feature uses only data at least 16 days old, so nothing leaks from the forecast period.
- **Model:** one LightGBM model for all series, trained on the last two years.

## Results

Validation RMSLE (lower is better):

| Model | RMSLE |
|---|---|
| Baseline: mean of the last 16 days | 0.522 |
| Baseline: same weekday, last 8 weeks | 0.521 |
| LightGBM | **0.413** |

![Actual vs predicted total sales on the validation period](reports/figures/validation_actual_vs_pred.png)

The model follows the weekly pattern but misses a few days by about 20-25% (1-2 and 12-13 August).

What was learned along the way:

- Sales have a strong weekly pattern (Sunday is about 63% above Thursday) and a December peak every year.
- Promotions look related to sales, but in a sample series every Friday had a promotion, so the effect cannot be separated from the weekday effect.
- The April 2016 peak is the Manabi earthquake, a one-off event.
- Store city, type and cluster, holidays (national, regional, local) and the oil price did not improve the score beyond the noise level. Training only on recent data helped slightly.
- The error is spread across many low-volume families. The worst is `SCHOOL AND OFFICE SUPPLIES`, whose seasonal peak came earlier in 2017 than in previous years.
- Differences of about 0.005 between experiments are within noise, because validation covers only 16 days.

## Forecast

The final model is retrained on all data up to 15 Aug 2017 and predicts the 16 days in `test.csv` (16 to 31 Aug 2017). The predictions are saved in `data/processed/submission.csv`, in the format of `sample_submission.csv`.

![Total daily sales: history and 16-day forecast](reports/figures/forecast_16_days.png)

There is no ground truth for this period, so the validation score above is the estimate of its quality.

## Notebooks

1. `01_eda_and_baseline.ipynb`: data checks, trend and seasonality, split, metric, baselines.
2. `02_features.ipynb`: the features (code in `src/features.py`), with checks.
3. `03_modeling.ipynb`: experiments, validation and error analysis.
4. `04_forecast.ipynb`: final training and the 16-day forecast.

## App

`streamlit_app.py` is a small Streamlit app: pick a store and a product family and see recent sales, the 16-day forecast and the validation result. It reads small files from `app/data/` (recent history, the forecast and the validation predictions), so it does not need the raw data or the model.

![Streamlit app: sales history and 16-day forecast](reports/figures/app_screenshot.png)

```powershell
.\.venv\Scripts\python.exe -m src.prepare_app_data   # rebuild app/data/ (needs data/raw/)
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

To deploy it for free, push the repository to GitHub and create an app on Streamlit Community Cloud with `streamlit_app.py` as the main file.

## Setup

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```
