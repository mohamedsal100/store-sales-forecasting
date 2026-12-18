from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

DATA = Path(__file__).parent / "app" / "data"
ALL = "All"
BASELINE_RMSLE = 0.521
MODEL_RMSLE = 0.413

st.set_page_config(page_title="Store sales forecast", page_icon=":material/show_chart:", layout="wide")


@st.cache_data
def load(name: str) -> pd.DataFrame:
    return pd.read_parquet(DATA / f"{name}.parquet")


history, forecast, validation = load("history"), load("forecast"), load("validation")


def select(df: pd.DataFrame, store, family) -> pd.DataFrame:
    if store != ALL:
        df = df[df["store_nbr"] == store]
    if family != ALL:
        df = df[df["family"] == family]
    return df


def line_chart(data: pd.DataFrame, series: list[str], alt: str, key: str) -> None:
    st.echarts_chart(
        {
            "legend": {},
            "tooltip": {"trigger": "axis", "valueFormatter": "%,d"},
            "dataset": {"source": data},
            "xAxis": {"type": "time"},
            "yAxis": {},
            "series": [
                {"type": "line", "name": s, "showSymbol": False, "encode": {"x": "date", "y": s}} for s in series
            ],
        },
        height=380,
        alt=alt,
        key=key,
    )


st.title("Store sales forecast")
st.caption(
    "Daily sales for Favorita stores in Ecuador. A LightGBM model forecasts the next 16 days "
    "(16 to 31 August 2017) for each store and product family."
)

with st.sidebar:
    st.header("Choose a series")
    store = st.selectbox("Store", [ALL] + sorted(history["store_nbr"].unique().tolist()), key="store")
    family = st.selectbox("Product family", [ALL] + sorted(history["family"].unique().tolist()), key="family")
    st.caption("Choose All to add up every store or every family.")

hist = select(history, store, family).groupby("date")["sales"].sum()
fc = select(forecast, store, family).groupby("date")["sales"].sum()

tab_forecast, tab_validation, tab_about = st.tabs(["Forecast", "How good is it?", "About"])

with tab_forecast:
    last16 = hist.iloc[-16:].sum()
    next16 = fc.sum()
    change = (next16 / last16 - 1) * 100 if last16 else 0.0
    left, mid, right = st.columns(3)
    left.metric("Sales, last 16 days", f"{last16:,.0f}")
    mid.metric("Forecast, next 16 days", f"{next16:,.0f}", delta=f"{change:+.1f}% vs last 16 days")
    right.metric("Forecast period", "16 to 31 Aug 2017")

    chart_df = pd.concat([hist.rename("Actual"), fc.rename("Forecast")], axis=1).rename_axis("date").reset_index()
    line_chart(
        chart_df,
        ["Actual", "Forecast"],
        alt="Daily sales for the last 120 days and the 16-day forecast, which continues the weekly pattern",
        key="forecast_chart",
    )

with tab_validation:
    st.write(
        "To test the model, the last 16 days of known data (31 July to 15 August 2017) were hidden, "
        "forecast, and compared with what really happened."
    )
    val = select(validation, store, family)
    series_rmsle = float(np.sqrt(np.mean((np.log1p(val["pred"]) - np.log1p(val["sales"])) ** 2)))

    c1, c2, c3 = st.columns(3)
    c1.metric("Baseline error, all series", f"{BASELINE_RMSLE:.3f}", help="RMSLE of the 'same weekday' baseline. Lower is better.")
    c2.metric("Model error, all series", f"{MODEL_RMSLE:.3f}", delta=f"{(MODEL_RMSLE / BASELINE_RMSLE - 1) * 100:.0f}% vs baseline", delta_color="inverse")
    c3.metric("Model error, your selection", f"{series_rmsle:.3f}")

    vdf = (
        val.groupby("date")[["sales", "pred"]].sum().rename(columns={"sales": "Actual", "pred": "Predicted"}).reset_index()
    )
    line_chart(vdf, ["Actual", "Predicted"], alt="Actual and predicted daily sales for the 16 validation days", key="validation_chart")

with tab_about:
    st.markdown(
        """
**Data.** Kaggle "Store Sales - Time Series Forecasting": 54 stores, 33 product families, about 1,800 daily series from 2013 to August 2017.

**Model.** One LightGBM model for all series. Features: sales 16, 21, 28 and 35 days ago, 7 and 28 day rolling means, day of week, promotions, store and family. Every feature is at least 16 days old, so nothing leaks from the forecast period.

**Metric.** RMSLE, the competition metric (lower is better). Baseline 0.521, model 0.413.

**Limits.** Validation covers only 16 days, so small differences between experiments are noise. Holidays, oil price and store type were tested and did not help. The weakest families are low-volume or seasonal ones, such as school supplies.
        """
    )
