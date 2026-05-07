import json
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from prophet import Prophet
from statsmodels.tsa.statespace.sarimax import SARIMAX
from tensorflow.keras.models import load_model

app = FastAPI(title="Sales Forecasting API")

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
INDEX_PATH = MODELS_DIR / "index.json"


class ForecastRequest(BaseModel):
    state: str
    weeks: int = 8


def slugify(text: str) -> str:
    return "".join(c.lower() if c.isalnum() else "_" for c in text).strip("_")


def load_index():
    if not INDEX_PATH.exists():
        raise FileNotFoundError("models/index.json not found. Run src/train.py first.")
    with open(INDEX_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


INDEX = {}
STATE_TO_MANIFEST = {}
STATE_NAMES = {}


@app.on_event("startup")
def startup_event():
    global INDEX, STATE_TO_MANIFEST, STATE_NAMES
    INDEX = load_index()
    STATE_TO_MANIFEST = INDEX
    STATE_NAMES = {k.lower(): k for k in INDEX.keys()}


def load_manifest_for_state(state: str):
    key = state.strip().lower()
    if key not in STATE_TO_MANIFEST:
        raise HTTPException(status_code=404, detail=f"State '{state}' not found.")
    with open(STATE_TO_MANIFEST[key], "r", encoding="utf-8") as f:
        return json.load(f)


def forecast_sarima(model, weeks):
    steps = weeks * 7
    preds = model.get_forecast(steps=steps).predicted_mean.values
    return preds


def forecast_prophet(model, history_df, weeks):
    steps = weeks * 7
    future = model.make_future_dataframe(periods=steps, freq="D")
    fc = model.predict(future)
    return fc["yhat"].tail(steps).values


def forecast_xgb(artifact, history_df, weeks):
    model = artifact["model"]
    feature_cols = artifact["feature_cols"]
    date_col = "Date"
    target_col = "Total"

    work = history_df.copy().sort_values(date_col).reset_index(drop=True)
    work[date_col] = pd.to_datetime(work[date_col], errors="coerce")
    work[target_col] = pd.to_numeric(work[target_col], errors="coerce")

    steps = weeks * 7
    preds = []

    for _ in range(steps):
        next_date = work[date_col].iloc[-1] + pd.Timedelta(days=1)

        row = {
            date_col: next_date,
            target_col: np.nan,
            "State": work["State"].iloc[-1],
        }

        if "Category" in work.columns:
            row["Category"] = work["Category"].iloc[-1]

        temp = pd.concat([work[[c for c in work.columns if c in ["State", "Category", "Date", "Total"]]], pd.DataFrame([row])], ignore_index=True)
        temp["Date"] = pd.to_datetime(temp["Date"], errors="coerce")
        temp["Total"] = pd.to_numeric(temp["Total"], errors="coerce")

        temp["day_of_week"] = temp["Date"].dt.dayofweek
        temp["month"] = temp["Date"].dt.month
        temp["holiday_flag"] = 0

        for lag in [1, 7, 30]:
            temp[f"lag_{lag}"] = temp.groupby("State")["Total"].shift(lag)

        shifted = temp.groupby("State")["Total"].shift(1)
        for window in [7, 30]:
            temp[f"rolling_mean_{window}"] = (
                shifted.groupby(temp["State"])
                .transform(lambda s: s.rolling(window=window, min_periods=window).mean())
            )
            temp[f"rolling_std_{window}"] = (
                shifted.groupby(temp["State"])
                .transform(lambda s: s.rolling(window=window, min_periods=window).std())
            )

        pred_row = temp.tail(1).reindex(columns=feature_cols, fill_value=0)
        pred_row = pred_row.apply(pd.to_numeric, errors="coerce").fillna(0)

        pred = float(model.predict(pred_row)[0])
        preds.append(pred)

        new_actual = {
            "Date": next_date,
            "Total": pred,
            "State": work["State"].iloc[-1],
        }
        if "Category" in work.columns:
            new_actual["Category"] = work["Category"].iloc[-1]

        work = pd.concat([work, pd.DataFrame([new_actual])], ignore_index=True)

    return np.array(preds)


def forecast_lstm(model, meta, history_df, weeks):
    scaler = meta["scaler"]
    lookback = meta["lookback"]
    feature_cols = meta["feature_cols"]

    work = history_df.copy().sort_values("Date").reset_index(drop=True)
    work["Date"] = pd.to_datetime(work["Date"], errors="coerce")
    work["Total"] = pd.to_numeric(work["Total"], errors="coerce")

    work["y_scaled"] = scaler.transform(work[["Total"]])
    work["dow_norm"] = work["Date"].dt.dayofweek / 6.0
    work["month_norm"] = work["Date"].dt.month / 12.0
    work["holiday_flag"] = 0.0

    steps = weeks * 7
    preds = []

    for _ in range(steps):
        seq = work.tail(lookback)[feature_cols].values.reshape(1, lookback, len(feature_cols))
        pred_scaled = float(model.predict(seq, verbose=0)[0, 0])
        pred = float(scaler.inverse_transform([[pred_scaled]])[0, 0])
        preds.append(pred)

        next_date = work["Date"].iloc[-1] + pd.Timedelta(days=1)
        new_row = {
            "Date": next_date,
            "Total": pred,
            "State": work["State"].iloc[-1],
            "y_scaled": pred_scaled,
            "dow_norm": next_date.dayofweek / 6.0,
            "month_norm": next_date.month / 12.0,
            "holiday_flag": 0.0,
        }
        if "Category" in work.columns:
            new_row["Category"] = work["Category"].iloc[-1]

        work = pd.concat([work, pd.DataFrame([new_row])], ignore_index=True)

    return np.array(preds)


@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/states")
def get_states():
    return {
        "available_states": sorted(list(INDEX.keys()))
    }
    
@app.get("/model-info/{state}")
def model_info(state: str):
    manifest = load_manifest_for_state(state)
    return manifest

@app.post("/predict")
def predict_sales(request: ForecastRequest):
    manifest = load_manifest_for_state(request.state)
    history_df = joblib.load(manifest["history_path"])

    best_model_name = manifest["best_model_name"]
    best_model_info = next(m for m in manifest["models"] if m["model_name"] == best_model_name)

    if best_model_name == "sarima":
        model = joblib.load(best_model_info["artifact_path"])
        preds = forecast_sarima(model, request.weeks)

    elif best_model_name == "prophet":
        model = joblib.load(best_model_info["artifact_path"])
        preds = forecast_prophet(model, history_df, request.weeks)

    elif best_model_name == "xgboost":
        artifact = joblib.load(best_model_info["artifact_path"])
        preds = forecast_xgb(artifact, history_df, request.weeks)

    elif best_model_name == "lstm":
        model = load_model(best_model_info["artifact_path"])
        meta = joblib.load(best_model_info["meta_path"])
        preds = forecast_lstm(model, meta, history_df, request.weeks)

    else:
        raise HTTPException(status_code=500, detail="Unknown best model type.")

    start_date = pd.to_datetime(history_df["Date"]).max() + pd.Timedelta(days=1)
    dates = pd.date_range(start_date, periods=request.weeks * 7, freq="D")

    daily_forecast = [
        {"date": d.strftime("%Y-%m-%d"), "predicted_sales": round(float(p), 2)}
        for d, p in zip(dates, preds)
    ]

    weekly_df = pd.DataFrame(daily_forecast)
    weekly_df["date"] = pd.to_datetime(weekly_df["date"])
    weekly_summary = (
        weekly_df.set_index("date")["predicted_sales"]
        .resample("W")
        .sum()
        .reset_index()
    )
    weekly_forecast = [
        {"week_end": d.strftime("%Y-%m-%d"), "predicted_sales": round(float(v), 2)}
        for d, v in zip(weekly_summary["date"], weekly_summary["predicted_sales"])
    ]

    return {
        "state": request.state,
        "best_model": best_model_name,
        "validation_rmse": manifest["best_rmse"],
        "validation_mae": manifest["best_mae"],
        "daily_forecast": daily_forecast,
        "weekly_forecast": weekly_forecast,
    }