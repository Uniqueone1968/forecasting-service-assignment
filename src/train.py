import json
import math
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.models import Sequential

from data_prep import TimeSeriesPreprocessor

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "Forecasting-Case-Study.xlsx"
MODELS_DIR = BASE_DIR / "models"
INDEX_PATH = MODELS_DIR / "index.json"


def slugify(text: str) -> str:
    return "".join(c.lower() if c.isalnum() else "_" for c in text).strip("_")


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def mape(y_true, y_pred):
    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)
    denom = np.where(y_true == 0, 1e-8, y_true)
    return float(np.mean(np.abs((y_true - y_pred) / denom)) * 100)


def load_data(path: Path) -> pd.DataFrame:
    return pd.read_excel(path, engine="openpyxl")


def train_sarima(train_df, val_len, date_col, target_col):
    series = pd.to_numeric(train_df[target_col], errors="coerce").astype(float)

    model = SARIMAX(
        series,
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, 7),
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    results = model.fit(disp=False)
    preds = results.get_forecast(steps=val_len).predicted_mean.values
    return results, preds


def train_prophet(train_df, val_len, date_col, target_col):
    prophet_df = train_df[[date_col, target_col]].copy()
    prophet_df = prophet_df.rename(columns={date_col: "ds", target_col: "y"})
    prophet_df["ds"] = pd.to_datetime(prophet_df["ds"], errors="coerce")
    prophet_df["y"] = pd.to_numeric(prophet_df["y"], errors="coerce")

    model = Prophet(
        yearly_seasonality=False,
        weekly_seasonality=True,
        daily_seasonality=False,
    )
    model.fit(prophet_df)

    future = model.make_future_dataframe(periods=val_len, freq="D")
    forecast = model.predict(future)
    preds = forecast["yhat"].tail(val_len).values
    return model, preds


def build_xgb_features(df, date_col, target_col, group_col):
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.sort_values([group_col, date_col]).reset_index(drop=True)

    df["day_of_week"] = df[date_col].dt.dayofweek
    df["month"] = df[date_col].dt.month
    df["holiday_flag"] = 0

    for lag in [1, 7, 30]:
        df[f"lag_{lag}"] = df.groupby(group_col)[target_col].shift(lag)

    shifted = df.groupby(group_col)[target_col].shift(1)
    for window in [7, 30]:
        df[f"rolling_mean_{window}"] = (
            shifted.groupby(df[group_col])
            .transform(lambda s: s.rolling(window=window, min_periods=window).mean())
        )
        df[f"rolling_std_{window}"] = (
            shifted.groupby(df[group_col])
            .transform(lambda s: s.rolling(window=window, min_periods=window).std())
        )

    return df.dropna().reset_index(drop=True)


def train_xgboost(train_df, val_df, date_col, target_col):
    cat_cols = train_df.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    cat_cols = [c for c in cat_cols if c not in [date_col]]

    train_enc = pd.get_dummies(train_df, columns=cat_cols, drop_first=True)
    val_enc = pd.get_dummies(val_df, columns=cat_cols, drop_first=True)

    feature_cols = [c for c in train_enc.columns if c not in [date_col, target_col]]

    X_train = train_enc[feature_cols].apply(pd.to_numeric, errors="coerce").fillna(0)
    y_train = pd.to_numeric(train_enc[target_col], errors="coerce").fillna(0)

    X_val = val_enc.reindex(columns=feature_cols, fill_value=0)
    X_val = X_val.apply(pd.to_numeric, errors="coerce").fillna(0)
    y_val = pd.to_numeric(val_enc[target_col], errors="coerce").fillna(0)

    model = xgb.XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1,
        tree_method="hist",
    )
    model.fit(X_train, y_train)
    preds = model.predict(X_val)

    artifact = {
        "model": model,
        "feature_cols": feature_cols,
        "categorical_cols": cat_cols,
    }
    return artifact, preds


def build_lstm_frame(df, date_col, target_col, holiday_country="IN"):
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.sort_values(date_col).reset_index(drop=True)

    scaler = MinMaxScaler()
    df["y_scaled"] = scaler.fit_transform(df[[target_col]].astype(float))

    df["dow_norm"] = df[date_col].dt.dayofweek / 6.0
    df["month_norm"] = df[date_col].dt.month / 12.0
    df["holiday_flag"] = 0.0

    return df, scaler


def make_lstm_sequences(df, lookback=30):
    feature_cols = ["y_scaled", "dow_norm", "month_norm", "holiday_flag"]
    X, y = [], []
    for i in range(lookback, len(df)):
        X.append(df[feature_cols].iloc[i - lookback:i].values)
        y.append(df["y_scaled"].iloc[i])
    return np.array(X), np.array(y), feature_cols


def train_lstm(train_df, val_df, date_col, target_col):
    if len(train_df) < 60:
        raise ValueError("Not enough data for LSTM after split.")

    lookback = 30
    train_frame, scaler = build_lstm_frame(train_df, date_col, target_col)
    val_frame, _ = build_lstm_frame(pd.concat([train_df.tail(lookback), val_df], ignore_index=True), date_col, target_col)

    X_train, y_train, feature_cols = make_lstm_sequences(train_frame, lookback=lookback)
    if len(X_train) == 0:
        raise ValueError("Could not create LSTM sequences.")

    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(lookback, len(feature_cols))),
        Dropout(0.2),
        LSTM(32),
        Dense(1),
    ])
    model.compile(optimizer="adam", loss="mse")

    es = EarlyStopping(monitor="loss", patience=5, restore_best_weights=True)

    model.fit(
        X_train,
        y_train,
        epochs=30,
        batch_size=16,
        verbose=0,
        callbacks=[es],
    )

    # recursive validation
    history = train_frame.copy()
    preds = []

    for _ in range(len(val_df)):
        seq = history.tail(lookback)[feature_cols].values.reshape(1, lookback, len(feature_cols))
        pred_scaled = float(model.predict(seq, verbose=0)[0, 0])
        pred = float(scaler.inverse_transform([[pred_scaled]])[0, 0])
        preds.append(pred)

        next_date = history[date_col].iloc[-1] + pd.Timedelta(days=1)
        new_row = {
            date_col: next_date,
            target_col: pred,
            "y_scaled": pred_scaled,
            "dow_norm": next_date.dayofweek / 6.0,
            "month_norm": next_date.month / 12.0,
            "holiday_flag": 0.0,
        }
        history = pd.concat([history, pd.DataFrame([new_row])], ignore_index=True)

    artifact = {
        "model": model,
        "scaler": scaler,
        "lookback": lookback,
        "feature_cols": feature_cols,
    }
    return artifact, np.array(preds)


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading data...")
    df = load_data(DATA_PATH)

    expected_cols = {"State", "Date", "Total"}
    missing = expected_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    prep = TimeSeriesPreprocessor(date_col="Date", target_col="Total", group_col="State", holiday_country="IN")

    print("Cleaning data...")
    df_clean = prep.handle_missing_dates(df)

    all_states = sorted(df_clean["State"].astype(str).str.strip().unique().tolist())
    index_data = {}

    for state in all_states:
        print(f"\n==============================")
        print(f"Training state: {state}")
        print(f"==============================")

        state_slug = slugify(state)
        state_dir = MODELS_DIR / state_slug
        state_dir.mkdir(parents=True, exist_ok=True)

        state_df = df_clean[df_clean["State"].astype(str).str.strip() == state].copy()
        state_df = state_df.sort_values("Date").reset_index(drop=True)

        feature_df = prep.create_features(state_df)
        train_df, val_df = prep.get_train_val_split(feature_df, test_weeks=8)

        if len(val_df) == 0 or len(train_df) < 60:
            print(f"Skipping {state}: not enough train/validation data.")
            continue

        # keep history for API forecasting
        joblib.dump(state_df, state_dir / "history.joblib")

        results = []

        # SARIMA
        try:
            sarima_model, sarima_preds = train_sarima(train_df, len(val_df), "Date", "Total")
            sarima_rmse = rmse(val_df["Total"], sarima_preds)
            sarima_mae = float(mean_absolute_error(val_df["Total"], sarima_preds))
            joblib.dump(sarima_model, state_dir / "sarima.joblib")
            results.append({
                "model_name": "sarima",
                "rmse": sarima_rmse,
                "mae": sarima_mae,
                "artifact_path": str(state_dir / "sarima.joblib"),
            })
            print(f"SARIMA RMSE: {sarima_rmse:.2f}")
        except Exception as e:
            print(f"SARIMA failed for {state}: {e}")

        # Prophet
        try:
            prophet_model, prophet_preds = train_prophet(train_df, len(val_df), "Date", "Total")
            prophet_rmse = rmse(val_df["Total"], prophet_preds)
            prophet_mae = float(mean_absolute_error(val_df["Total"], prophet_preds))
            joblib.dump(prophet_model, state_dir / "prophet.joblib")
            results.append({
                "model_name": "prophet",
                "rmse": prophet_rmse,
                "mae": prophet_mae,
                "artifact_path": str(state_dir / "prophet.joblib"),
            })
            print(f"Prophet RMSE: {prophet_rmse:.2f}")
        except Exception as e:
            print(f"Prophet failed for {state}: {e}")

        # XGBoost
        try:
            xgb_artifact, xgb_preds = train_xgboost(train_df, val_df, "Date", "Total")
            xgb_rmse = rmse(val_df["Total"], xgb_preds)
            xgb_mae = float(mean_absolute_error(val_df["Total"], xgb_preds))
            joblib.dump(xgb_artifact, state_dir / "xgb.joblib")
            results.append({
                "model_name": "xgboost",
                "rmse": xgb_rmse,
                "mae": xgb_mae,
                "artifact_path": str(state_dir / "xgb.joblib"),
            })
            print(f"XGBoost RMSE: {xgb_rmse:.2f}")
        except Exception as e:
            print(f"XGBoost failed for {state}: {e}")

        # LSTM
        try:
            lstm_artifact, lstm_preds = train_lstm(train_df, val_df, "Date", "Total")
            lstm_rmse = rmse(val_df["Total"], lstm_preds)
            lstm_mae = float(mean_absolute_error(val_df["Total"], lstm_preds))
            lstm_artifact["model"].save(state_dir / "lstm.keras")
            joblib.dump({
                "scaler": lstm_artifact["scaler"],
                "lookback": lstm_artifact["lookback"],
                "feature_cols": lstm_artifact["feature_cols"],
            }, state_dir / "lstm_meta.joblib")
            results.append({
                "model_name": "lstm",
                "rmse": lstm_rmse,
                "mae": lstm_mae,
                "artifact_path": str(state_dir / "lstm.keras"),
                "meta_path": str(state_dir / "lstm_meta.joblib"),
            })
            print(f"LSTM RMSE: {lstm_rmse:.2f}")
        except Exception as e:
            print(f"LSTM failed for {state}: {e}")

        if not results:
            print(f"No valid model trained for {state}.")
            continue

        best = sorted(results, key=lambda x: x["rmse"])[0]
        print(f"Best model for {state}: {best['model_name']} | RMSE: {best['rmse']:.2f}")

        manifest = {
            "state": state,
            "state_slug": state_slug,
            "best_model_name": best["model_name"],
            "best_rmse": best["rmse"],
            "best_mae": best["mae"],
            "train_end_date": str(train_df["Date"].max().date()),
            "val_end_date": str(val_df["Date"].max().date()),
            "history_path": str(state_dir / "history.joblib"),
            "models": results,
        }

        with open(state_dir / "manifest.json", "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

        index_data[state.lower()] = str(state_dir / "manifest.json")

    with open(INDEX_PATH, "w", encoding="utf-8") as f:
        json.dump(index_data, f, indent=2)

    print("\nTraining complete for all states.")
    print(f"Index saved to: {INDEX_PATH}")


if __name__ == "__main__":
    main()