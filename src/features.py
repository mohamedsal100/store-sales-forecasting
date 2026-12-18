"""Feature engineering shared by the notebooks.

Every lag is at least 16 days, so a feature never uses sales that are
unknown when forecasting 16 days ahead.
"""
import numpy as np
import pandas as pd

KEYS = ["store_nbr", "family"]

FEATURES = [
    "store_nbr", "family", "onpromotion", "dow",
    "lag_16", "lag_21", "lag_28", "lag_35",
    "roll_7", "roll_28", "same_dow_mean",
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add lag, rolling, calendar features and the log target.

    `df` can contain future rows (test) with empty `sales`.
    """
    df = df.sort_values(KEYS + ["date"]).reset_index(drop=True)

    sales = df.groupby(KEYS)["sales"]
    for lag in (16, 21, 28, 35):
        df[f"lag_{lag}"] = sales.shift(lag)

    lag16 = df.groupby(KEYS)["lag_16"]
    df["roll_7"] = lag16.transform(lambda s: s.rolling(7).mean())
    df["roll_28"] = lag16.transform(lambda s: s.rolling(28).mean())
    df["same_dow_mean"] = df[["lag_21", "lag_28", "lag_35"]].mean(axis=1)

    df["dow"] = df["date"].dt.day_of_week
    df["family"] = df["family"].astype("category")
    df["store_nbr"] = df["store_nbr"].astype("category")
    df["target"] = np.log1p(df["sales"])
    return df


HOLIDAY_FEATURES = ["hol_national", "hol_regional", "hol_local"]
OIL_FEATURES = ["oil_lag16", "oil_roll7"]


def add_holidays(df: pd.DataFrame, holidays: pd.DataFrame, stores: pd.DataFrame) -> pd.DataFrame:
    """Flag national, regional (same state) and local (same city) holidays.

    A holiday moved to another day (`transferred = True`) was a normal working
    day, so it is dropped; the `Transfer` row is the day it was really taken.
    Events (e.g. the 2016 earthquake) and `Work Day` rows are not holidays.
    """
    h = holidays[holidays["type"].isin(["Holiday", "Additional", "Bridge", "Transfer"]) & ~holidays["transferred"]]
    st = stores[["store_nbr", "city", "state"]]
    df = df.copy()
    df["store_nbr"] = df["store_nbr"].astype(int)
    df = df.merge(st, on="store_nbr", how="left")

    def flag(locale, store_col):
        keys = h.loc[h["locale"] == locale, ["date", "locale_name"]].drop_duplicates()
        if store_col is None:
            return df["date"].isin(keys["date"]).astype(int)
        pairs = set(zip(keys["date"], keys["locale_name"]))
        return pd.Series([(d, v) in pairs for d, v in zip(df["date"], df[store_col])], index=df.index).astype(int)

    df["hol_national"] = flag("National", None)
    df["hol_regional"] = flag("Regional", "state")
    df["hol_local"] = flag("Local", "city")
    df["store_nbr"] = df["store_nbr"].astype("category")
    return df.drop(columns=["city", "state"])


def add_oil(df: pd.DataFrame, oil: pd.DataFrame) -> pd.DataFrame:
    """Oil price lagged by 16 days (so it is 'known' at forecast time) and its 7-day mean."""
    o = oil.set_index("date")["dcoilwtico"].reindex(pd.date_range(oil["date"].min(), oil["date"].max())).ffill().bfill()
    lagged = o.shift(16)
    out = pd.DataFrame({"date": o.index, "oil_lag16": lagged.values, "oil_roll7": lagged.rolling(7).mean().values})
    return df.merge(out, on="date", how="left")
