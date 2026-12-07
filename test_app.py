"""Tests de l'API avec le TestClient de FastAPI (atelier 4)."""

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.dummy import DummyClassifier
from sklearn.preprocessing import StandardScaler

import app as api

CLIENT = {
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


@pytest.fixture
def client(tmp_path, monkeypatch):
    """API avec un faux modèle (prédit toujours 1) et un scaler ajusté."""
    frame = pd.DataFrame([{**CLIENT, "Gender": 0}, {**CLIENT, "Gender": 1}])
    joblib.dump(StandardScaler().fit(frame), tmp_path / "scaler.joblib")
    model = DummyClassifier(strategy="constant", constant=1).fit(frame, [0, 1])
    joblib.dump(model, tmp_path / "model.joblib")
    monkeypatch.setattr(api, "MODEL_PATH", tmp_path / "model.joblib")
    monkeypatch.setattr(api, "SCALER_PATH", tmp_path / "scaler.joblib")
    with TestClient(api.app) as test_client:
        yield test_client


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True}


def test_predict(client):
    response = client.post("/predict", json=CLIENT)
    assert response.status_code == 200
    assert response.json() == {"prediction": 1, "label": "Le client quitte la banque"}


def test_predict_missing_feature(client):
    response = client.post(
        "/predict", json={k: v for k, v in CLIENT.items() if k != "Age"}
    )
    assert response.status_code == 422


def test_predict_text_instead_of_number(client):
    response = client.post("/predict", json={**CLIENT, "Age": "quarante"})
    assert response.status_code == 422


def test_predict_out_of_range(client):
    response = client.post("/predict", json={**CLIENT, "NumOfProducts": 9})
    assert response.status_code == 422


def test_predict_without_model(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "MODEL_PATH", tmp_path / "absent.joblib")
    with TestClient(api.app) as test_client:
        assert test_client.get("/health").json()["model_loaded"] is False
        assert test_client.post("/predict", json=CLIENT).status_code == 503
