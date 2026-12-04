from typing import Literal

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from model_pipeline import load_model, predict

MODEL_PATH = "model.joblib"
SCALER_PATH = "scaler.joblib"

model = load_model(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)
app = FastAPI()


class Client(BaseModel):
    CreditScore: int
    Geography: Literal["France", "Germany", "Spain"]
    Gender: Literal["Female", "Male"]
    Age: int
    Tenure: int
    Balance: float
    NumOfProducts: int
    HasCrCard: int
    IsActiveMember: int
    EstimatedSalary: float


@app.post("/predict")
def predict_route(client: Client):
    try:
        return {"prediction": predict(client.model_dump(), model, scaler)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
