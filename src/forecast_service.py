from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from .data_prep import load_clean_daily

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"


class ConstantModel:
    """A tiny constant predictor used when training data is insufficient."""

    def __init__(self, v: float):
        self.v = float(v)

    def predict(self, X_in):
        n = len(X_in)
        return [self.v] * n


def _train_and_save_model(model_path: Path, crop: str):
    """Train a simple RandomForest on the processed data for `crop` and save it."""
    daily = load_clean_daily(crop=crop)

    df = daily.copy()
    df = df.sort_values("Date")
    df["day_of_week"] = df["Date"].dt.weekday
    df["month"] = df["Date"].dt.month
    df["weekofyear"] = df["Date"].dt.isocalendar().week.astype(int)

    df["lag_1"] = df["Avg_Modal_Price"].shift(1)
    df["lag_3"] = df["Avg_Modal_Price"].shift(3)
    df["lag_7"] = df["Avg_Modal_Price"].shift(7)

    df["roll_mean_7"] = df["Avg_Modal_Price"].rolling(7, min_periods=1).mean().shift(1)
    df["roll_std_7"] = df["Avg_Modal_Price"].rolling(7, min_periods=1).std().shift(1).fillna(0.0)
    df["roll_mean_14"] = df["Avg_Modal_Price"].rolling(14, min_periods=1).mean().shift(1)

    df = df.dropna(subset=["lag_1", "lag_3", "lag_7"])

    feature_cols = [
        "day_of_week",
        "month",
        "weekofyear",
        "lag_1",
        "lag_3",
        "lag_7",
        "roll_mean_7",
        "roll_std_7",
        "roll_mean_14",
    ]
    X = df[feature_cols]
    y = df["Avg_Modal_Price"]

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    if len(X) < 5:
        last_val = float(daily["Avg_Modal_Price"].mean()) if len(daily) > 0 else 0.0
        if last_val == 0.0 and len(daily) > 0:
            last_val = float(daily["Avg_Modal_Price"].iloc[-1])

        model = ConstantModel(last_val)
        joblib.dump(model, model_path)
        return model

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X, y)

    joblib.dump(model, model_path)
    return model


def load_model(crop: str = "onion"):
    """
    Load the trained RandomForest model for `crop`. If the model file is
    missing, train a simple model on the processed data and save it.
    """
    model_path = MODELS_DIR / f"{crop.lower()}_maharashtra_rf.pkl"
    if not model_path.exists():
        model = _train_and_save_model(model_path, crop)
        return model

    try:
        model = joblib.load(model_path)
        return model
    except Exception:
        model = _train_and_save_model(model_path, crop)
        return model


def make_forecast(crop: str = "onion", horizon_days: int = 7) -> pd.DataFrame:
    """
    Iterative multi-step forecast for `horizon_days` into the future,
    for the given `crop`.

    Uses the trained RF model and simulates future days by
    updating lag and rolling features with predicted values.
    """

    model = load_model(crop=crop)
    daily = load_clean_daily(crop=crop)

    daily = daily.sort_values("Date")

    prices = daily.set_index("Date")["Avg_Modal_Price"].copy()
    prices = prices.sort_index()

    last_date = prices.index.max()
    last_actual = prices.iloc[-1]

    # Forecast dates are anchored to TODAY, not the last historical date,
    # since the dataset's history may end well before the present.
    # The model still uses the actual historical price series for its
    # lag/rolling features - only the *labeled* forecast dates change.
    anchor_date = pd.Timestamp.now().normalize()

    forecast_rows = []
    correction = 0.0

    for i in range(1, horizon_days + 1):
        future_date = anchor_date + pd.Timedelta(days=i)

        history = prices.sort_index()

        lag_1 = history.iloc[-1]
        lag_3 = history.iloc[-3] if len(history) >= 3 else lag_1
        lag_7 = history.iloc[-7] if len(history) >= 7 else lag_3

        last_7 = history.iloc[-7:] if len(history) >= 7 else history
        roll_mean_7 = last_7.mean()
        roll_std_7 = last_7.std() if len(last_7) > 1 else 0.0

        last_14 = history.iloc[-14:] if len(history) >= 14 else history
        roll_mean_14 = last_14.mean()

        dow = future_date.weekday()
        month = future_date.month
        weekofyear = future_date.isocalendar().week

        feature_row = pd.DataFrame([{
            "day_of_week": dow,
            "month": month,
            "weekofyear": int(weekofyear),
            "lag_1": lag_1,
            "lag_3": lag_3,
            "lag_7": lag_7,
            "roll_mean_7": roll_mean_7,
            "roll_std_7": roll_std_7,
            "roll_mean_14": roll_mean_14,
        }])

        pred_price = float(model.predict(feature_row)[0])

        if isinstance(model, ConstantModel):
            weekly_factor = 1.0 + 0.05 * (dow - 3) / 7
            pred_price = pred_price * weekly_factor

        if i == 1:
            if abs(pred_price - last_actual) > (0.1 * last_actual):
                correction = last_actual - pred_price
                correction *= 0.8

        final_price = pred_price + correction

        forecast_rows.append({
            "Date": future_date,
            "Predicted_Price": final_price,
        })

        prices.loc[future_date] = final_price

    forecast_df = pd.DataFrame(forecast_rows)
    forecast_df["Date"] = pd.to_datetime(forecast_df["Date"])
    return forecast_df