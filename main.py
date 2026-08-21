from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from src.data_prep import load_clean_daily
from src.forecast_service import make_forecast

app = FastAPI(title="Agri-Market Price Forecast API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "OPTIONS"],
    allow_headers=["*"],
)

ALLOWED_CROPS = {"onion", "tomato", "potato", "wheat", "rice"}

_daily_cache = {}


def get_daily_series(crop: str):
    if crop not in _daily_cache:
        _daily_cache[crop] = load_clean_daily(crop=crop)
    return _daily_cache[crop]


@app.get("/")
def home():
    return {"status": "ok", "message": "Agri-Market forecast API is running"}


@app.get("/healthz")
def healthz():
    return {"status": "ok"}


@app.get("/crops")
def crops():
    return {"crops": sorted(ALLOWED_CROPS)}


@app.get("/history")
def history(crop: str = "onion", days: int = 90):
    """Last N days of historical average price for the given crop."""
    crop = crop.lower()
    if crop not in ALLOWED_CROPS:
        raise HTTPException(status_code=422, detail=f"crop must be one of {sorted(ALLOWED_CROPS)}")

    try:
        df = get_daily_series(crop)
    except FileNotFoundError as error:
        raise HTTPException(status_code=500, detail=str(error)) from error

    recent = df.tail(days)
    return {
        "crop": crop,
        "dates": recent["Date"].astype(str).tolist(),
        "avg_modal_price": recent["Avg_Modal_Price"].tolist(),
    }


@app.get("/forecast")
def forecast(crop: str = "onion", horizon: int = 7):
    """Forecast the next `horizon` days of average price for the given crop."""
    crop = crop.lower()
    if crop not in ALLOWED_CROPS:
        raise HTTPException(status_code=422, detail=f"crop must be one of {sorted(ALLOWED_CROPS)}")
    if horizon < 1 or horizon > 14:
        raise HTTPException(status_code=422, detail="horizon must be between 1 and 14 days")

    try:
        result = make_forecast(crop=crop, horizon_days=horizon)
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Forecasting failed: {error}") from error

    return {
        "crop": crop,
        "horizon": horizon,
        "dates": result["Date"].astype(str).tolist(),
        "predicted_price": result["Predicted_Price"].tolist(),
    }