"""Pipeline ML modularisé pour la prédiction du churn (Churn_Modelling.csv).

Chaque étape du notebook est encapsulée dans une fonction réutilisable :
prepare_data, train_model, evaluate_model, save_model, load_model, predict.
"""

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

DEFAULT_DATA_PATH = "Churn_Modelling.csv"
DEFAULT_MODEL_PATH = "model.joblib"
DEFAULT_SCALER_PATH = "scaler.joblib"


def prepare_data(
    data_path=DEFAULT_DATA_PATH, scaler_path=DEFAULT_SCALER_PATH, *, fit_scaler=True
):
    """Charge et prétraite les données.

    Args:
        data_path: chemin du fichier CSV.
        scaler_path: où sauvegarder le StandardScaler ajusté.

    Returns:
        (x_train_scaled, x_test_scaled, y_train, y_test)
    """
    # Encodeur pour transformer les données catégoriques en numériques
    encoder = LabelEncoder()

    # Chargement des données depuis le fichier CSV
    data = pd.read_csv(data_path)

    # Suppression des colonnes inutiles pour la prédiction (le nom et le pays)
    data = data.drop(["Surname", "Geography"], axis=1)

    # Encodage de la colonne "Gender" ("Male" -> 1, "Female" -> 0)
    data["Gender"] = encoder.fit_transform(data["Gender"])

    # Suppression des lignes avec des données manquantes
    data = data.dropna()

    # Séparation caractéristiques (X) / cible (y)
    X = data.drop(["Exited", "RowNumber", "CustomerId"], axis=1)
    y = data["Exited"]

    # Division train (80 %) / test (20 %)
    x_train, x_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=1
    )

    # Normalisation : fit sur le train, transform sur le test
    scaler = StandardScaler().fit(x_train) if fit_scaler else joblib.load(scaler_path)
    x_train_scaled = scaler.transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    # Sauvegarde du scaler pour une utilisation ultérieure
    if fit_scaler:
        joblib.dump(scaler, scaler_path)

    return x_train_scaled, x_test_scaled, y_train, y_test


def train_model(x_train, y_train):
    """Entraîne un RandomForestClassifier (100 arbres, random_state=1).

    Returns:
        Le modèle entraîné.
    """
    model = RandomForestClassifier(n_estimators=100, random_state=1)
    model.fit(x_train, y_train)
    return model


def evaluate_model(model, x_test, y_test):
    """Évalue le modèle sur le jeu de test.

    Returns:
        L'accuracy (float).
    """
    y_pred = model.predict(x_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy}")
    return accuracy


def save_model(model, model_path=DEFAULT_MODEL_PATH):
    """Sauvegarde le modèle entraîné avec joblib."""
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")


def load_model(model_path=DEFAULT_MODEL_PATH):
    """Charge un modèle sauvegardé avec joblib.

    Returns:
        Le modèle chargé.
    """
    model = joblib.load(model_path)
    print(f"Model loaded from {model_path}")
    return model


def predict(features, model_path=DEFAULT_MODEL_PATH, *, model=None):
    """Prédit les étiquettes pour des caractéristiques déjà normalisées.

    Returns:
        np.ndarray des prédictions (0 = reste, 1 = quitte).
    """
    if model is None:
        model = joblib.load(model_path)
    return np.asarray(model.predict(features))
