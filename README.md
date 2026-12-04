# Prédiction du churn bancaire — pipeline MLOps avec Prefect

Ce projet prédit si un client d'une banque va **quitter la banque (churn)** et
automatise tout le cycle de vie du modèle avec **Prefect** : récupération du code,
contrôle qualité, préparation des données, entraînement, évaluation, prédiction,
planification des exécutions et déclenchement automatique à chaque `git push`.

Réalisé dans le cadre du module MLOps (ESPRIT, 4DASi14) — ateliers 2 (modularisation)
et 3 (automatisation avec Prefect).

## Le problème test test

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
          git push
GitHub ────────────► webhook ──► ngrok (URL https publique)
                                    │  tunnel sortant
                                    ▼
                         webhook.py (FastAPI, port 8000)
                         vérifie la signature HMAC
                                    │  run_deployment("code/ml-pipeline-code")
                                    ▼
                         Prefect server (API + UI, port 4200)
                                    │
                                    ▼
                         Worker : deploiement_prefect.py
                         exécute les flows de pipeline_prefect.py
                                    │
                                    ▼
                         artifacts/ : model.joblib, scaler.joblib, predictions.csv
```

## Structure du dépôt

| Fichier | Rôle |
|---|---|
| `model_pipeline.py` | Code ML modulaire : `prepare_data`, `train_model`, `evaluate_model`, `save_model`, `load_model`, `predict` |
| `main.py` | Exécution manuelle des étapes en ligne de commande (`--prepare`, `--train`, `--evaluate`, `--predict`, `--save`, `--load`) |
| `pipeline_prefect.py` | Tasks et flows Prefect du pipeline |
| `deploiement_prefect.py` | Enregistre chaque flow comme déploiement avec sa planification et lance le worker |
| `webhook.py` | Récepteur du webhook GitHub qui déclenche le flow `code` |
| `test_model_pipeline.py` | Tests unitaires : un cas normal et un cas limite par fonction |
| `requirements.txt` | Dépendances avec versions figées |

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
5. **`predict`** : charge le modèle et renvoie 0/1 pour chaque client.

## Le pipeline Prefect (`pipeline_prefect.py`)

Chaque étape est une **task** ; un **flow** enchaîne plusieurs tasks. La première task
de chaque flow (`checkout`) **clone le dépôt GitHub** dans un dossier temporaire :
le pipeline exécute toujours la version poussée du code.

| Task | Action |
|---|---|
| `checkout` | `git clone --depth 1` du dépôt (`MLOPS_REPO`) |
| `install` | `pip install -r requirements.txt` |
| `format_code` | Formatage avec **black** |
| `lint` | Qualité du code avec **ruff** |
| `security` | Analyse de sécurité avec **bandit** (sévérité moyenne et haute) |
| `tests` | Tests unitaires avec **pytest** |
| `prepare` | Préparation des données |
| `train_model` | Entraînement |
| `save` | Sauvegarde du modèle et de son scaler dans `artifacts/` |
| `load` | Chargement du modèle |
| `evaluate` | Calcul de l'accuracy |
| `predict` | Prédictions écrites dans `artifacts/predictions.csv` |
| `clean` | Suppression des artefacts générés |

Les outils de qualité et de sécurité ne ciblent que `model_pipeline.py`, `main.py` et
`pipeline_prefect.py`, pour ne pas analyser l'environnement virtuel.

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

Le fuseau `Africa/Tunis` est précisé dans chaque planification : sans lui, Prefect
utilise l'UTC et les exécutions auraient lieu une heure plus tard. Le worker traite
une exécution à la fois (`limit=1`) pour que deux flows n'écrivent pas les artefacts
en même temps.

## Webhook GitHub (`webhook.py`)

- GitHub envoie une requête `POST /github` à chaque push, via l'URL publique ngrok.
- La requête est signée avec un secret partagé (HMAC-SHA256, en-tête
  `X-Hub-Signature-256`) ; une signature incorrecte est refusée (**403**).
- Seuls les événements `push` déclenchent le déploiement `code/ml-pipeline-code`.
- L'identifiant de livraison GitHub sert de clé d'idempotence : une livraison renvoyée
  ne lance pas deux exécutions.

## Tests (`test_model_pipeline.py`)

13 tests sur un petit CSV fictif de 10 lignes et un `DummyClassifier` au comportement
connu. Chaque fonction a un **cas normal** (résultat attendu) et un **cas limite**
(fichier absent, données vides, tailles incohérentes → exception attendue). Un test
supplémentaire vérifie que l'évaluation réutilise le scaler enregistré.

```bash
python -m pytest -q
```

## Installation

Prérequis : Python 3.12, Git, ngrok (compte configuré) pour le webhook.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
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

## Lancement

Dans chaque terminal : `source .env.local`.

| Terminal | Commande | Rôle |
|---|---|---|
| 1 | `prefect server start --host 127.0.0.1` | Serveur Prefect : base de données + UI sur http://127.0.0.1:4200 |
| 2 | `python deploiement_prefect.py` | Enregistre les 7 déploiements et exécute les runs (worker) |
| 3 | `prefect deployment run all/ml-pipeline-all` | Déclenchement manuel (`prefect deployment ls` pour la liste) |
| 4 | `python -m uvicorn webhook:app --host 127.0.0.1 --port 8000` | Récepteur du webhook |
| 5 | `ngrok http 8000` | URL publique pour GitHub |

Dans GitHub (Settings → Webhooks) : URL `https://<url-ngrok>/github`, type
`application/json`, même secret, événement `push`. Un push produit une livraison
HTTP 200 et une exécution `code/ml-pipeline-code` visible dans Prefect.

Exécution directe d'un flow, sans serveur :

```bash
python pipeline_prefect.py --flow all
```

Exécution manuelle des étapes ML :

```bash
python main.py --train
python main.py --evaluate
python main.py --predict
```

## Fichiers exclus du dépôt

Données (`*.csv`), modèles générés (`*.joblib`, `artifacts/`), environnements virtuels,
secrets (`.env*`), caches, journaux et base locale de Prefect (`.prefect-local/`).
