
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import pandas as pd
import joblib
from pathlib import Path

from src.data import prepare_data

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "artifacts" / "best_model.joblib"

app = FastAPI(
    title="Country Carbon Emissions Prediction API",
    description="Predict CO2 emissions per capita for individual countries or all countries.",
    version="1.0.0"
)

# Load the trained model and prepared dataset
model = joblib.load(MODEL_PATH)
df = prepare_data()


class PredictionRequest(BaseModel):
    country: str
    year: int = Field(ge=2000, le=2022)
    gdp_per_capita: float = Field(ge=0)
    energy_per_capita: float = Field(ge=0)


class AllCountriesRequest(BaseModel):
    year: int = Field(ge=2000, le=2022)


@app.get("/")
def home():
    return {
        "message": "Carbon Emissions Prediction API is running",
        "docs": "/docs"
    }


@app.get("/countries")
def get_countries():
    countries = sorted(df["country"].unique().tolist())
    return {
        "total_countries": len(countries),
        "countries": countries
    }


@app.post("/predict")
def predict_country(request: PredictionRequest):
    country_data = df[df["country"] == request.country]

    if country_data.empty:
        raise HTTPException(status_code=404, detail="Country not found")

    input_data = pd.DataFrame([{
        "country": request.country,
        "year": request.year,
        "gdp_per_capita": request.gdp_per_capita,
        "energy_per_capita": request.energy_per_capita
    }])

    prediction = float(model.predict(input_data)[0])

    return {
        "country": request.country,
        "year": request.year,
        "predicted_co2_per_capita": round(prediction, 4),
        "unit": "tonnes per person"
    }


@app.post("/predict/all")
def predict_all_countries(request: AllCountriesRequest):
    predictions = []

    for country in sorted(df["country"].unique()):
        country_data = df[df["country"] == country]

        input_data = pd.DataFrame([{
            "country": country,
            "year": request.year,
            "gdp_per_capita": float(country_data["gdp_per_capita"].median()),
            "energy_per_capita": float(country_data["energy_per_capita"].median())
        }])

        prediction = float(model.predict(input_data)[0])

        predictions.append({
            "country": country,
            "predicted_co2_per_capita": round(prediction, 4)
        })

    average = sum(
        item["predicted_co2_per_capita"] for item in predictions
    ) / len(predictions)

    return {
        "year": request.year,
        "total_countries": len(predictions),
        "average_predicted_co2_per_capita": round(average, 4),
        "unit": "tonnes per person",
        "predictions": predictions
    }
