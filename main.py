
import os
import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field


# --------------------------------
# 1. Initialize FastAPI
# --------------------------------

app = FastAPI(
    title="Movie Box Office Revenue Predictor",
    description="Machine Learning API for predicting movie revenue",
    version="1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)


# --------------------------------
# 2. Load Trained Model
# --------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.joblib")

model = None


@app.on_event("startup")
def load_model():
    global model

    if not os.path.exists(MODEL_PATH):
        raise RuntimeError(
            "model.joblib not found. Train the model first."
        )

    model = joblib.load(MODEL_PATH)
    print("Movie revenue prediction model loaded successfully!")


# --------------------------------
# 3. Input Data Structure
# --------------------------------

class MovieData(BaseModel):

    year: int = Field(..., ge=1888, le=2100)
    genres: str
    rating: float = Field(..., ge=0, le=10)
    vote_count: int = Field(..., ge=0)
    original_language: str
    production_countries: str


# --------------------------------
# 4. Home Route
# --------------------------------

@app.get("/")
def home():

    return {
        "message": "Welcome to Movie Box Office Revenue Predictor API",
        "status": "Running"
    }


# --------------------------------
# 5. Health Check
# --------------------------------

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model_loaded": model is not None
    }


# --------------------------------
# 6. Prediction Route
# --------------------------------

@app.post("/predict")
def predict(data: MovieData):

    try:

        input_data = pd.DataFrame([{
            "Year": data.year,
            "Genres": data.genres,
            "Rating": data.rating,
            "Vote_Count": data.vote_count,
            "Original_Language": data.original_language,
            "Production_Countries": data.production_countries
        }])

        prediction = model.predict(input_data)[0]

        prediction = max(0, float(prediction))

        return {
            "success": True,
            "predicted_revenue": round(prediction, 2),
            "currency": "USD",
            "message": "Movie revenue predicted successfully"
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
