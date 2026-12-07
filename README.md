# Prédiction du churn bancaire — pipeline MLOps avec Prefect, FastAPI et Streamlit

Ce projet prédit si un client d'une banque va **quitter la banque (churn)** et
automatise tout le cycle de vie du modèle : récupération du code, contrôle qualité,
préparation des données, entraînement, évaluation, prédiction, planification des
exécutions et déclenchement automatique à chaque `git push` (**Prefect**). Le modèle
est ensuite exposé comme service REST (**FastAPI**) et utilisable depuis une interface
web (**Streamlit**).

Réalisé dans le cadre du module MLOps (ESPRIT, 4DASi14) :

| Atelier | Sujet | Branche |
|---|---|---|
| 2 | Modularisation du code | `main` |
| 3 | Automatisation avec Prefect, déploiements planifiés, webhook GitHub | `main` |
| 4 | Exposition de `predict()` via FastAPI | `tp4-fastapi` (fusionnée dans `main`) |
| 4 bis | Interface web Streamlit pour l'API | `tp4bis-streamlit` (fusionnée dans `main`) |

## Le problème

- **Données :** `Churn_Modelling.csv`, 10 000 clients, 14 colonnes.
- **Cible :** `Exited` (1 = le client a quitté la banque, 0 = il est resté).
  Environ **20 %** des clients sont partis.
- **Variables utilisées (9) :** `CreditScore`, `Gender`, `Age`, `Tenure`, `Balance`,
  `NumOfProducts`, `HasCrCard`, `IsActiveMember`, `EstimatedSalary`.
  `RowNumber`, `CustomerId`, `Surname` et `Geography` sont retirées.
- **Modèle :** `RandomForestClassifier` (100 arbres, `random_state=1`).
- **Résultat :** **accuracy = 0,856** sur le jeu de test (20 %), contre environ 0,80
  pour une référence qui prédirait toujours « reste ».

Le jeu de données n'est pas versionné (voir `.gitignore`) : il est fourni par le cours
et son chemin est donné par la variable `MLOPS_DATA`.

## Architecture

```
 Automatisation (atelier 3)                     Service (ateliers 4 et 4 bis)

          git push                               Utilisateur (navigateur)
GitHub ────────────► ngrok (URL https)                 │ formulaire
                        │ tunnel sortant               ▼
                        ▼                        Streamlit  streamlit_app.py :8501
              webhook.py :9000                         │ POST /predict (JSON)
              vérifie la signature HMAC                ▼
                        │ run_deployment         FastAPI    app.py :8000
                        ▼                              │ modèle chargé une fois
              Prefect server :4200                     ▼
                        │                        artifacts/model.joblib + scaler.joblib
                        ▼                              ▲
              Worker deploiement_prefect.py            │ produits par les flows
              exécute les flows ───────────────────────┘ all / train
```

Chaque couche a un seul rôle : le pipeline produit le modèle, l'API garde la logique
ML, l'interface ne fait qu'afficher. Remplacer Streamlit par une autre interface ne
changerait pas l'API.

## Structure du dépôt

| Fichier | Rôle |
|---|---|
| `model_pipeline.py` | Code ML modulaire : `prepare_data`, `train_model`, `evaluate_model`, `save_model`, `load_model`, `predict` |
| `main.py` | Exécution manuelle des étapes en ligne de commande (`--prepare`, `--train`, `--evaluate`, `--predict`, `--save`, `--load`) |
| `pipeline_prefect.py` | Tasks et flows Prefect (dont les flows `api` et `ui`) |
| `deploiement_prefect.py` | Enregistre chaque flow comme déploiement avec sa planification et lance le worker |
| `webhook.py` | Récepteur du webhook GitHub qui déclenche le flow `code` |
| `app.py` | API REST FastAPI : `POST /predict`, `GET /health` |
| `streamlit_app.py` | Interface web qui appelle l'API |
| `test_model_pipeline.py` | Tests du code ML : un cas normal et un cas limite par fonction |
| `test_app.py` | Tests de l'API avec le `TestClient` de FastAPI |
| `requirements.txt` | Dépendances avec versions figées |
| `docs/screenshots/` | Captures d'écran des ateliers 4 et 4 bis |

## Le code ML (`model_pipeline.py`)

1. **`prepare_data`** : lecture du CSV, suppression des colonnes inutiles, encodage de
   `Gender` (Female/Male → 0/1), suppression des lignes incomplètes, découpage
   80 % entraînement / 20 % test, puis normalisation avec `StandardScaler`.
   Le scaler est ajusté **uniquement sur l'entraînement** (pas de fuite de données) et
   sauvegardé. Pour l'évaluation et la prédiction, `fit_scaler=False` recharge ce même
   scaler afin que les nouvelles données soient transformées à l'identique.
2. **`train_model`** : entraîne la forêt aléatoire.
3. **`evaluate_model`** : calcule et affiche l'accuracy sur le jeu de test.
4. **`save_model` / `load_model`** : sauvegarde et chargement du modèle avec `joblib`.
5. **`predict`** : renvoie 0/1 pour chaque client. Elle accepte un modèle déjà chargé
   (`model=`), ce qui permet à l'API de ne pas relire le fichier à chaque requête.

## Atelier 3 — Pipeline Prefect (`pipeline_prefect.py`)

Chaque étape est une **task** ; un **flow** enchaîne plusieurs tasks. La première task
de chaque flow de traitement (`checkout`) **clone le dépôt GitHub** dans un dossier
temporaire : le pipeline exécute toujours la version poussée du code.

| Task | Action |
|---|---|
| `checkout` | `git clone --depth 1` du dépôt (`MLOPS_REPO`) |
| `install` | `pip install -r requirements.txt` |
| `format_code` | Formatage avec **black** |
| `lint` | Qualité du code avec **ruff** |
| `security` | Analyse de sécurité avec **bandit** (sévérité moyenne et haute) |
| `tests` | Tests unitaires avec **pytest** (code ML et API) |
| `prepare` | Préparation des données |
| `train_model` | Entraînement |
| `save` | Sauvegarde du modèle et de son scaler dans `artifacts/` |
| `load` | Chargement du modèle |
| `evaluate` | Calcul de l'accuracy |
| `predict` | Prédictions écrites dans `artifacts/predictions.csv` |
| `clean` | Suppression des artefacts générés |
| `serve_api` | Lance l'API FastAPI avec Uvicorn (atelier 4) |
| `serve_ui` | Lance l'interface Streamlit (atelier 4 bis) |

Les outils de qualité et de sécurité ne ciblent que les fichiers du projet
(`model_pipeline.py`, `main.py`, `pipeline_prefect.py`, `app.py`, `streamlit_app.py`),
pour ne pas analyser l'environnement virtuel.

### Flows et planification

| Flow | Étapes | Planification (Africa/Tunis) |
|---|---|---|
| `all` | checkout → install → black → ruff → bandit → pytest → prepare → train → save → evaluate | Tous les jours à 2 h (`0 2 * * *`) |
| `train` | checkout → prepare → train → save | Chaque lundi à 3 h (`0 3 * * 1`) |
| `predict` | checkout → prepare → predict | Toutes les heures (`0 * * * *`) |
| `code` | checkout → install → black → ruff → bandit → pytest | Manuel, ou à chaque push via le webhook |
| `evaluate` | checkout → prepare → load → evaluate | Manuel |
| `install` | checkout → install | Manuel |
| `clean` | checkout → clean | Manuel |
| `api` | serve_api (reste en cours d'exécution) | Manuel |
| `ui` | serve_ui (reste en cours d'exécution) | Manuel |

Le fuseau `Africa/Tunis` est précisé dans chaque planification : sans lui, Prefect
utilise l'UTC et les exécutions auraient lieu une heure plus tard. Le worker traite
une exécution à la fois (`limit=1`) pour que deux flows n'écrivent pas les artefacts
en même temps.

### Webhook GitHub (`webhook.py`)

- GitHub envoie une requête `POST /github` à chaque push, via l'URL publique ngrok.
- La requête est signée avec un secret partagé (HMAC-SHA256, en-tête
  `X-Hub-Signature-256`) ; une signature incorrecte est refusée (**403**).
- Seuls les événements `push` déclenchent le déploiement `code/ml-pipeline-code`.
- L'identifiant de livraison GitHub sert de clé d'idempotence : une livraison renvoyée
  ne lance pas deux exécutions.
- Le récepteur écoute sur le port **9000**, car le port 8000 est réservé à l'API de
  l'atelier 4.

## Atelier 4 — API FastAPI (`app.py`)

Le modèle devient un service REST utilisable par n'importe quelle application
(Streamlit, Angular, script…), sans connaître Python ni le modèle.

| Élément | Implémentation |
|---|---|
| Chemin du modèle | Constante `MODEL_PATH` (`artifacts/model.joblib`, ou `MLOPS_ARTIFACTS`) |
| Chargement | `load_model()` de `model_pipeline.py`, **une seule fois** au démarrage (`lifespan`), avec le scaler de l'entraînement |
| Schéma d'entrée | Classe Pydantic `Client` : un attribut par feature, même nom et bon type que dans le CSV, bornes avec `Field` (ex. `Age` entre 18 et 100, `NumOfProducts` entre 1 et 4), champs inconnus refusés |
| Route `POST /predict` | Encode `Gender` comme à l'entraînement, remet les colonnes dans l'ordre du scaler, normalise, appelle `predict()` de `model_pipeline.py`, convertit le résultat NumPy en `int` |
| Réponse | `{"prediction": 1, "label": "Le client quitte la banque"}` |
| Erreurs | **422** données invalides (Pydantic), **503** modèle non entraîné, **500** erreur pendant la prédiction (`HTTPException`) |
| Route `GET /health` (bonus) | `{"status": "ok", "model_loaded": true}` |
| Tests (bonus) | `test_app.py` avec `TestClient` : santé, prédiction, champ manquant, texte au lieu d'un nombre, valeur hors bornes, modèle absent |

`app.py` ne réécrit pas la logique ML : il réutilise `load_model()` et `predict()`.

### Lancer l'API

```bash
uvicorn app:app --host 127.0.0.1 --port 8000          # directement
python pipeline_prefect.py --flow api                  # via le flow Prefect api
nohup uvicorn app:app --host 127.0.0.1 --port 8000 > uvicorn.log 2>&1 &   # en arrière-plan
```

L'API écoute sur `127.0.0.1` (machine locale) : l'adresse `0.0.0.0` de l'énoncé sert à
joindre WSL depuis Windows et déclenche l'alerte Bandit B104 ; elle n'est pas nécessaire
ici.

### Documentation interactive Swagger — http://127.0.0.1:8000/docs

![Swagger UI : routes /health et /predict](docs/screenshots/tp4-01-swagger.jpg)

**Try it out** : l'exemple de requête est prérempli à partir du schéma Pydantic.

![Corps de la requête prérempli](docs/screenshots/tp4-02-try-it-out.jpg)

**Réponse 200** avec la prédiction, et la commande `curl` équivalente :

![Réponse 200](docs/screenshots/tp4-03-predict-200.jpg)

**Réponse 422** : du texte à la place d'un nombre dans `Age`, la validation Pydantic
indique le champ fautif.

![Réponse 422](docs/screenshots/tp4-04-predict-422.jpg)

### Route `/health`

![GET /health](docs/screenshots/tp4-05-health.png)

### Test depuis le terminal

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"CreditScore": 619, "Gender": "Female", "Age": 42, "Tenure": 2, "Balance": 0.0,
       "NumOfProducts": 1, "HasCrCard": 1, "IsActiveMember": 1, "EstimatedSalary": 101348.88}'
# {"prediction":1,"label":"Le client quitte la banque"}
```

### Flow Prefect `api`

`python pipeline_prefect.py --flow api` : le flow reste **en cours d'exécution** tant
que le serveur tourne (arrêt avec Ctrl+C), et `/docs` répond pendant ce temps.

![Flow api en cours dans Prefect](docs/screenshots/tp4-06-prefect-api-flow.jpg)

## Atelier 4 bis — Interface Streamlit (`streamlit_app.py`)

Une page web qui permet à un utilisateur non technique d'obtenir une prédiction sans
écrire de JSON. La page n'importe pas le modèle : elle appelle l'API.

| Élément | Implémentation |
|---|---|
| Adresse de l'API | Constante `API_URL` (`http://127.0.0.1:8000`, ou `MLOPS_API_URL`) |
| Page | `st.set_page_config`, `st.title`, `st.write` |
| Formulaire | `st.form` + `st.form_submit_button` : envoi uniquement au clic |
| Champs | `st.slider` / `st.number_input` avec bornes réalistes et valeurs par défaut, `st.selectbox` pour le sexe, la carte et le statut de membre |
| Appel de l'API | `requests.post(..., json=..., timeout=5)` vers `/predict` |
| Attente / résultat | `st.spinner`, puis `st.metric` + `st.success` (client fidèle) ou `st.warning` (départ probable) |
| Erreurs | API injoignable, délai dépassé, données refusées (422, avec les champs fautifs), modèle non chargé (503), erreur interne (500) : messages clairs avec `st.error`, sans trace Python |
| État de l'API | Barre latérale : appel à `/health` (timeout 2 s), indicateur vert / orange / rouge |
| Bonus | Onglet **Fichier CSV** (`st.file_uploader` + `st.dataframe`) : une prédiction par ligne ; flow Prefect `ui` |

### Lancer l'interface (l'API doit tourner)

```bash
streamlit run streamlit_app.py --server.port 8501     # directement
python pipeline_prefect.py --flow ui                   # via le flow Prefect ui
```

Puis ouvrir http://localhost:8501.

### Formulaire et état de l'API

![Formulaire Streamlit, API en ligne](docs/screenshots/tp4bis-01-formulaire.jpg)

### Prédictions

Client de 40 ans, actif, un produit : **client fidèle**. La même requête envoyée à
`/predict` renvoie aussi `{"prediction": 0}`.

![Client fidèle](docs/screenshots/tp4bis-02-client-reste.jpg)

Client de 60 ans, inactif, trois produits : **départ probable**, identique à `/predict`.

![Départ probable](docs/screenshots/tp4bis-03-client-quitte.jpg)

### API arrêtée

La barre latérale passe au rouge et la page affiche un message compréhensible.

![API injoignable](docs/screenshots/tp4bis-04-api-arretee.jpg)

### API et interface lancées par Prefect

![Flows api et ui en cours dans Prefect](docs/screenshots/tp4bis-05-prefect-api-ui.png)

## Tests

19 tests, exécutés aussi par l'étape `tests` du pipeline :

- `test_model_pipeline.py` (13) : petit CSV fictif de 10 lignes et `DummyClassifier`
  au comportement connu ; un cas normal et un cas limite par fonction, plus un test
  vérifiant que l'évaluation réutilise le scaler enregistré.
- `test_app.py` (6) : API avec un faux modèle ; `/health`, prédiction valide (200),
  feature manquante, texte au lieu d'un nombre et valeur hors bornes (422),
  modèle absent (503).

```bash
python -m pytest -q
```

## Installation

Prérequis : Python 3.12, Git, ngrok (compte configuré) pour le webhook.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
pip check
```

Variables d'environnement (à placer dans un fichier `.env.local`, non versionné) :

```bash
export MLOPS_DATA=/chemin/vers/Churn_Modelling.csv
export MLOPS_REPO=git@github.com:ramizairi/TP-Prefect.git
export MLOPS_ARTIFACTS="$PWD/artifacts"
export PREFECT_API_URL=http://127.0.0.1:4200/api
export PREFECT_HOME="$PWD/.prefect-local"
export GITHUB_WEBHOOK_SECRET=...   # même valeur que dans GitHub
```

## Lancement complet

Dans chaque terminal : `source .env.local`.

| Terminal | Commande | Rôle |
|---|---|---|
| 1 | `prefect server start --host 127.0.0.1` | Serveur Prefect : base de données + UI sur http://127.0.0.1:4200 |
| 2 | `python deploiement_prefect.py` | Enregistre les déploiements et exécute les runs (worker) |
| 3 | `prefect deployment run all/ml-pipeline-all` | Entraîne le modèle (`prefect deployment ls` pour la liste) |
| 4 | `python pipeline_prefect.py --flow api` | API FastAPI sur http://127.0.0.1:8000/docs |
| 5 | `python pipeline_prefect.py --flow ui` | Interface Streamlit sur http://localhost:8501 |
| 6 | `python -m uvicorn webhook:app --host 127.0.0.1 --port 9000` | Récepteur du webhook |
| 7 | `ngrok http 9000` | URL publique pour GitHub |

Dans GitHub (Settings → Webhooks) : URL `https://<url-ngrok>/github`, type
`application/json`, même secret, événement `push`. Un push produit une livraison
HTTP 200 et une exécution `code/ml-pipeline-code` visible dans Prefect.

Exécution manuelle des étapes ML :

```bash
python main.py --train
python main.py --evaluate
python main.py --predict
```

## Fichiers exclus du dépôt

Données (`*.csv`), modèles générés (`*.joblib`, `artifacts/`), environnements virtuels,
secrets (`.env*`), caches, journaux (`*.log`) et base locale de Prefect
(`.prefect-local/`).
