"""API de prédiction du départ d'un client bancaire."""

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict

from model_pipeline import load_model, predict

ROOT = Path(__file__).resolve().parent
ART = Path(os.environ.get("MLOPS_ARTIFACTS", ROOT / "artifacts"))
MODEL_PATH = ART / "model.joblib"


@asynccontextmanager
async def lifespan(app):
    app.state.model = load_model(MODEL_PATH)
    app.state.scaler = joblib.load(ART / "scaler.joblib")
    yield


app = FastAPI(title="Prédiction du churn bancaire", lifespan=lifespan)


class Client(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    CreditScore: int
    Gender: Literal["Female", "Male"]
    Age: int
    Tenure: int
    Balance: float
    NumOfProducts: int
    HasCrCard: Literal[0, 1]
    IsActiveMember: Literal[0, 1]
    EstimatedSalary: float


@app.post("/predict")
def predict_client(client: Client, request: Request):
    """Prédit Exited (0 = reste, 1 = quitte la banque)."""
    values = client.model_dump()
    values["Gender"] = int(client.Gender == "Male")
    scaler = request.app.state.scaler
    frame = pd.DataFrame([values], columns=scaler.feature_names_in_)
    try:
        scaled = scaler.transform(frame)
        result = predict(scaled, model=request.app.state.model)
    except ValueError as exc:
        raise HTTPException(422, "Caractéristiques incompatibles.") from exc
    return {"prediction": int(result[0])}
