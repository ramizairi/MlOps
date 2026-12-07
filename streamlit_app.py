"""Interface web Streamlit pour l'API de prédiction du churn (atelier 4 bis).

Lancement : streamlit run streamlit_app.py --server.port 8501
L'API FastAPI (app.py) doit tourner sur API_URL. Toute la logique ML reste dans
l'API : cette page ne fait qu'envoyer des données et afficher le résultat.
"""

import os

import pandas as pd
import requests
import streamlit as st

API_URL = os.environ.get("MLOPS_API_URL", "http://127.0.0.1:8000")
FEATURES = [
    "CreditScore",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
]
YES_NO = {"Oui": 1, "Non": 0}


def api_status():
    """Appel rapide à /health : renvoie (joignable, modèle chargé)."""
    try:
        response = requests.get(f"{API_URL}/health", timeout=2)
        return response.ok, response.ok and response.json().get("model_loaded")
    except requests.RequestException:
        return False, False


def call_predict(client):
    """Envoie un client à /predict. Renvoie (résultat, message d'erreur)."""
    try:
        response = requests.post(f"{API_URL}/predict", json=client, timeout=5)
    except requests.ConnectionError:
        return None, "API injoignable : vérifier que uvicorn tourne sur " + API_URL
    except requests.Timeout:
        return None, "L'API n'a pas répondu à temps."
    if response.status_code == 200:
        return response.json(), None
    if response.status_code == 422:
        detail = response.json().get("detail")
        if isinstance(detail, list):
            fields = ", ".join(str(err["loc"][-1]) for err in detail)
            return None, f"Données refusées par l'API (champs : {fields})."
        return None, f"Données refusées par l'API : {detail}"
    if response.status_code == 503:
        return None, "Le modèle n'est pas chargé : lancer le flow train ou all."
    return None, f"Erreur interne de l'API (code {response.status_code})."


st.set_page_config(page_title="Prédiction du churn", page_icon="🏦", layout="wide")
st.title("Prédiction du départ d'un client")
st.write(
    "Renseignez le profil d'un client de la banque : le modèle (forêt aléatoire, "
    "servie par l'API FastAPI) prédit s'il risque de quitter la banque."
)

# Barre latérale : état de l'API
online, model_loaded = api_status()
st.sidebar.header("État de l'API")
st.sidebar.caption(API_URL)
if online and model_loaded:
    st.sidebar.success("🟢 API en ligne, modèle chargé")
elif online:
    st.sidebar.warning("🟠 API en ligne, modèle non chargé")
else:
    st.sidebar.error("🔴 API injoignable")
st.sidebar.markdown(f"[Documentation de l'API]({API_URL}/docs)")

single, batch = st.tabs(["Un client", "Fichier CSV"])

with single:
    # st.form : la page n'envoie les données qu'au clic sur le bouton
    with st.form("client"):
        left, right = st.columns(2)
        with left:
            credit_score = st.slider("Score de crédit", 300, 900, 650)
            age = st.number_input("Âge", min_value=18, max_value=100, value=40)
            tenure = st.slider("Ancienneté (années)", 0, 10, 5)
            products = st.selectbox("Nombre de produits", [1, 2, 3, 4])
            gender = st.selectbox("Sexe", ["Female", "Male"])
        with right:
            balance = st.number_input(
                "Solde du compte", min_value=0.0, max_value=300000.0, value=60000.0
            )
            salary = st.number_input(
                "Salaire estimé", min_value=0.0, max_value=250000.0, value=100000.0
            )
            has_card = st.selectbox("Possède une carte de crédit", list(YES_NO))
            active = st.selectbox("Membre actif", list(YES_NO))
        submitted = st.form_submit_button("Prédire", type="primary")

    if submitted:
        client = {
            "CreditScore": credit_score,
            "Gender": gender,
            "Age": int(age),
            "Tenure": tenure,
            "Balance": balance,
            "NumOfProducts": products,
            "HasCrCard": YES_NO[has_card],
            "IsActiveMember": YES_NO[active],
            "EstimatedSalary": salary,
        }
        with st.spinner("Prédiction en cours..."):
            result, error = call_predict(client)
        if error:
            st.error(error)
        elif result["prediction"] == 1:
            st.metric("Prédiction", "Départ probable")
            st.warning(f"⚠️ {result['label']}")
        else:
            st.metric("Prédiction", "Client fidèle")
            st.success(f"✅ {result['label']}")
        with st.expander("Données envoyées à l'API"):
            st.json(client)

with batch:
    st.write(
        "Importez un CSV avec les colonnes du jeu de données "
        "(par exemple un extrait de Churn_Modelling.csv). Une prédiction par ligne."
    )
    uploaded = st.file_uploader("Fichier CSV", type="csv")
    if uploaded is not None:
        frame = pd.read_csv(uploaded)
        missing = [name for name in FEATURES if name not in frame.columns]
        if missing:
            st.error(f"Colonnes manquantes : {', '.join(missing)}")
        else:
            rows = frame[FEATURES].head(200)
            predictions = []
            with st.spinner(f"Prédiction de {len(rows)} clients..."):
                for record in rows.to_dict(orient="records"):
                    result, error = call_predict(record)
                    if error:
                        st.error(error)
                        break
                    predictions.append(result)
            if len(predictions) == len(rows):
                rows = rows.assign(Prediction=[p["label"] for p in predictions])
                leaving = sum(p["prediction"] for p in predictions)
                st.metric("Départs prédits", f"{leaving} / {len(rows)}")
                st.dataframe(rows, use_container_width=True)
