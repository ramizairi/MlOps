"""API REST de prédiction du départ d'un client bancaire (atelier 4).

Lancement : uvicorn app:app --host 127.0.0.1 --port 8000
Documentation interactive : http://127.0.0.1:8000/docs
"""

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from model_pipeline import load_model, predict

ROOT = Path(__file__).resolve().parent
ART = Path(os.environ.get("MLOPS_ARTIFACTS", ROOT / "artifacts"))
MODEL_PATH = ART / "model.joblib"
SCALER_PATH = ART / "scaler.joblib"
LABELS = {0: "Le client reste", 1: "Le client quitte la banque"}


@asynccontextmanager
async def lifespan(app):
    """Charge le modèle et le scaler une seule fois, au démarrage du serveur."""
    try:
        app.state.model = load_model(MODEL_PATH)
        app.state.scaler = joblib.load(SCALER_PATH)
    except FileNotFoundError:
        print(f"Modèle introuvable dans {ART} : lancer le flow train ou all.")
        app.state.model = app.state.scaler = None
    yield


app = FastAPI(
    title="Prédiction du churn bancaire",
    description="Prédit si un client va quitter la banque (Exited).",
    version="1.0.0",
    lifespan=lifespan,
)


class Client(BaseModel):
    """Caractéristiques d'un client, mêmes noms que dans Churn_Modelling.csv."""

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
        json_schema_extra={
            "example": {
                "CreditScore": 619,
                "Gender": "Female",
                "Age": 42,
                "Tenure": 2,
                "Balance": 0.0,
                "NumOfProducts": 1,
                "HasCrCard": 1,
                "IsActiveMember": 1,
                "EstimatedSalary": 101348.88,
            }
        },
    )

    CreditScore: int = Field(ge=300, le=900, description="Score de crédit")
    Gender: Literal["Female", "Male"] = Field(description="Sexe du client")
    Age: int = Field(ge=18, le=100, description="Âge en années")
    Tenure: int = Field(ge=0, le=50, description="Ancienneté en années")
    Balance: float = Field(ge=0, description="Solde du compte")
    NumOfProducts: int = Field(ge=1, le=4, description="Nombre de produits")
    HasCrCard: Literal[0, 1] = Field(description="Possède une carte (1) ou non (0)")
    IsActiveMember: Literal[0, 1] = Field(description="Membre actif (1) ou non (0)")
    EstimatedSalary: float = Field(ge=0, description="Salaire estimé")


@app.get("/health")
def health(request: Request):
    """Indique si le service est démarré et si le modèle est chargé."""
    return {"status": "ok", "model_loaded": request.app.state.model is not None}


@app.post("/predict")
def predict_client(client: Client, request: Request):
    """Prédit Exited (0 = reste, 1 = quitte la banque) pour un client."""
    model, scaler = request.app.state.model, request.app.state.scaler
    if model is None:
        raise HTTPException(503, "Modèle non chargé : entraîner le modèle d'abord.")

    values = client.model_dump()
    # Même encodage qu'à l'entraînement (LabelEncoder : Female -> 0, Male -> 1)
    values["Gender"] = int(client.Gender == "Male")
    # Colonnes remises dans l'ordre utilisé à l'entraînement
    frame = pd.DataFrame([values], columns=scaler.feature_names_in_)
    try:
        scaled = scaler.transform(frame)
        result = int(predict(scaled, model=model)[0])
    except ValueError as exc:
        raise HTTPException(422, "Caractéristiques incompatibles.") from exc
    except Exception as exc:
        raise HTTPException(500, "Erreur pendant la prédiction.") from exc
    return {"prediction": result, "label": LABELS[result]}
