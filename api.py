
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field
import pandas as pd
import joblib
from pathlib import Path
import time
import threading

from src.data import prepare_data


# Project paths
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "artifacts" / "best_model.joblib"


# Initialize FastAPI
app = FastAPI(
    title="Country Carbon Emissions Prediction API",
    description="Predict CO2 emissions per capita for individual countries or all countries.",
    version="1.2.0"
)


# Lazy loading: load model and dataset only when required
model = None
df = None


def get_model():
    global model

    if model is None:
        model = joblib.load(MODEL_PATH)

    return model


def get_data():
    global df

    if df is None:
        df = prepare_data()

    return df


# Performance monitoring metrics
metrics = {
    "total_requests": 0,
    "successful_requests": 0,
    "failed_requests": 0,
    "total_response_time_ms": 0.0,
    "max_response_time_ms": 0.0
}

metrics_lock = threading.Lock()


# Middleware for API performance monitoring
@app.middleware("http")
async def monitor_performance(request: Request, call_next):
    start_time = time.perf_counter()
    status_code = 500

    try:
        response = await call_next(request)
        status_code = response.status_code
        return response

    finally:
        elapsed_ms = (time.perf_counter() - start_time) * 1000

        if request.url.path != "/metrics":
            with metrics_lock:
                metrics["total_requests"] += 1

                if status_code < 400:
                    metrics["successful_requests"] += 1
                else:
                    metrics["failed_requests"] += 1

                metrics["total_response_time_ms"] += elapsed_ms

                metrics["max_response_time_ms"] = max(
                    metrics["max_response_time_ms"],
                    elapsed_ms
                )


# Request models
class PredictionRequest(BaseModel):
    country: str
    year: int = Field(ge=2000, le=2022)
    gdp_per_capita: float = Field(ge=0)
    energy_per_capita: float = Field(ge=0)


class AllCountriesRequest(BaseModel):
    year: int = Field(ge=2000, le=2022)


# Home endpoint
@app.get("/")
def home():
    return {
        "message": "Carbon Emissions Prediction API is running",
        "docs": "/docs"
    }


# Performance metrics endpoint
@app.get("/metrics")
def get_metrics():
    with metrics_lock:
        total = metrics["total_requests"]

        return {
            "total_requests": total,
            "successful_requests": metrics["successful_requests"],
            "failed_requests": metrics["failed_requests"],
            "average_response_time_ms": round(
                metrics["total_response_time_ms"] / total, 3
            ) if total else 0,
            "max_response_time_ms": round(
                metrics["max_response_time_ms"], 3
            )
        }


# Get available countries
@app.get("/countries")
def get_countries():
    data = get_data()

    countries = sorted(data["country"].unique().tolist())

    return {
        "total_countries": len(countries),
        "countries": countries
    }


# Predict emissions for one country
@app.post("/predict")
def predict_country(request: PredictionRequest):
    data = get_data()
    prediction_model = get_model()

    country_data = data[data["country"] == request.country]

    if country_data.empty:
        raise HTTPException(
            status_code=404,
            detail="Country not found"
        )

    input_data = pd.DataFrame([{
        "country": request.country,
        "year": request.year,
        "gdp_per_capita": request.gdp_per_capita,
        "energy_per_capita": request.energy_per_capita
    }])

    prediction = float(prediction_model.predict(input_data)[0])

    return {
        "country": request.country,
        "year": request.year,
        "predicted_co2_per_capita": round(prediction, 4),
        "unit": "tonnes per person"
    }


# Predict emissions for all countries
@app.post("/predict/all")
def predict_all_countries(request: AllCountriesRequest):
    data = get_data()
    prediction_model = get_model()

    predictions = []

    for country in sorted(data["country"].unique()):

        country_data = data[data["country"] == country]

        input_data = pd.DataFrame([{
            "country": country,
            "year": request.year,
            "gdp_per_capita": float(
                country_data["gdp_per_capita"].median()
            ),
            "energy_per_capita": float(
                country_data["energy_per_capita"].median()
            )
        }])

        prediction = float(prediction_model.predict(input_data)[0])

        predictions.append({
            "country": country,
            "predicted_co2_per_capita": round(prediction, 4)
        })

    average = sum(
        item["predicted_co2_per_capita"]
        for item in predictions
    ) / len(predictions)

    return {
        "year": request.year,
        "total_countries": len(predictions),
        "average_predicted_co2_per_capita": round(average, 4),
        "unit": "tonnes per person",
        "predictions": predictions
    }
