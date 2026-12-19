from pathlib import Path
import json
import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACT_DIR = BASE_DIR / "model" / "artifacts"

MODEL_PATH = ARTIFACT_DIR / "flight_delay_model.joblib"
METRICS_PATH = ARTIFACT_DIR / "evaluation.json"

app = FastAPI(
    title="Flight Delay Prediction API",
    description="Classifies whether a domestic U.S. flight is expected to arrive at least 15 minutes late.",
    version="1.0.0"
)

model = None
threshold = None
metrics = None


@app.on_event("startup")
def load_model():
    global model, threshold, metrics

    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model not found: {MODEL_PATH}")

    if not METRICS_PATH.exists():
        raise RuntimeError(f"Evaluation file not found: {METRICS_PATH}")

    model = joblib.load(MODEL_PATH)

    with open(METRICS_PATH) as f:
        metrics = json.load(f)

    threshold = metrics["threshold"]

    print("Flight delay model is ready.")
    print(f"Classification threshold: {threshold:.4f}")


class FlightInput(BaseModel):
    airline: str = Field(min_length=2, max_length=3)
    origin: str = Field(min_length=3, max_length=3)
    destination: str = Field(min_length=3, max_length=3)

    month: int = Field(ge=1, le=12)
    day_of_week: int = Field(ge=1, le=7)

    departure_time: int = Field(ge=0, le=2359)
    arrival_time: int = Field(ge=0, le=2359)

    distance: float = Field(gt=0, le=10000)


@app.get("/")
def home():
    return {
        "message": "US Flight Delay Prediction API",
        "status": "running",
        "docs": "/docs"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": model is not None
    }


@app.get("/metrics")
def get_metrics():
    if metrics is None:
        raise HTTPException(
            status_code=503,
            detail="Model metrics unavailable"
        )

    return metrics


@app.post("/predict")
def predict(flight: FlightInput):

    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded"
        )

    if flight.origin.upper() == flight.destination.upper():
        raise HTTPException(
            status_code=400,
            detail="Origin and destination must be different."
        )

    dep_hour = flight.departure_time // 100
    dep_minute = flight.departure_time % 100
    arr_hour = flight.arrival_time // 100

    if dep_hour > 23 or dep_minute > 59:
        raise HTTPException(
            status_code=400,
            detail="Invalid scheduled departure time."
        )

    if arr_hour > 23 or flight.arrival_time % 100 > 59:
        raise HTTPException(
            status_code=400,
            detail="Invalid scheduled arrival time."
        )

    data = pd.DataFrame([{
        "Reporting_Airline": flight.airline.upper(),
        "Origin": flight.origin.upper(),
        "Dest": flight.destination.upper(),
        "Month": flight.month,
        "DayOfWeek": flight.day_of_week,
        "DepHour": dep_hour,
        "DepMinute": dep_minute,
        "ArrHour": arr_hour,
        "Distance": flight.distance
    }])

    try:
        probability = float(
            model.predict_proba(data)[0][1]
        )

        delayed = probability >= threshold

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )

    return {
        "prediction": int(delayed),
        "result": "Delayed" if delayed else "On Time",
        "delay_probability": round(probability, 4),
        "threshold": round(threshold, 4),
        "probability_percent": round(probability * 100, 2),
        "model": "Random Forest",
        "delay_definition": "Arrival delay of 15 minutes or more",
        "warning": (
            "Probability is an uncalibrated model score, "
            "not a guaranteed likelihood or measure of certainty."
        )
    }
