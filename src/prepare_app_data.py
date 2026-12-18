"""Build the small data files used by the Streamlit app (app/data/).

The app does not need the 120 MB training file or the model: it shows recent
history, the final 16-day forecast and the validation predictions.

Run from the project root:  python -m src.prepare_app_data
"""
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.features import FEATURES, build_features

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "app" / "data"
SPLIT = "2017-07-30"
PARAMS = {"objective": "regression", "metric": "rmse", "learning_rate": 0.05, "num_leaves": 64, "verbose": -1}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(ROOT / "data/raw/train.csv", parse_dates=["date"])
    submission = pd.read_csv(ROOT / "data/processed/submission.csv")
    test = pd.read_csv(ROOT / "data/raw/test.csv", parse_dates=["date"])

    # Last 120 days of real sales
    history = train[train["date"] > train["date"].max() - pd.Timedelta(days=120)]
    history[["date", "store_nbr", "family", "sales"]].to_parquet(OUT / "history.parquet", index=False)

    # Final forecast (already produced by notebook 04)
    forecast = test[["id", "date", "store_nbr", "family"]].merge(submission, on="id")
    forecast[["date", "store_nbr", "family", "sales"]].to_parquet(OUT / "forecast.parquet", index=False)

    # Validation predictions: same setup as notebook 03 (last two years, split at SPLIT)
    df = build_features(train)
    df = df[df["date"] >= "2015-08-01"]
    tr = df[df["date"] <= SPLIT].dropna(subset=FEATURES)
    va = df[df["date"] > SPLIT].copy()
    model = lgb.train(PARAMS, lgb.Dataset(tr[FEATURES], tr["target"]), num_boost_round=300)
    va["pred"] = np.clip(np.expm1(model.predict(va[FEATURES])), 0, None)
    rmsle = float(np.sqrt(np.mean((np.log1p(va["pred"]) - np.log1p(va["sales"])) ** 2)))
    print("validation RMSLE:", round(rmsle, 4))
    va["store_nbr"] = va["store_nbr"].astype(int)
    va["family"] = va["family"].astype(str)
    va[["date", "store_nbr", "family", "sales", "pred"]].to_parquet(OUT / "validation.parquet", index=False)


if __name__ == "__main__":
    main()
