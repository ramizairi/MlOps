# Automatiser avec Prefect

Projet de prédiction du départ des clients (Churn_Modelling.csv), Python 3.12.
Les commandes suivantes se lancent à la racine du projet. Sur le Mac de démonstration,
le projet TP-Prefect et le dossier ml_project sont voisins.

## Préparer la première exécution

Sur une autre machine, créer un environnement avec python3.12 -m venv .venv,
l’activer et exécuter python -m pip install -r requirements.txt. Placer le CSV
fourni en cours à un emplacement connu. Installer Git et, pour un webhook public,
le client officiel ngrok avec un compte configuré.

Depuis une archive ZIP, initialiser le dépôt avant d’utiliser le mode local.
Ignorer cette étape dans un clone ou dans le projet déjà préparé sur le Mac.

    git init
    git add .
    git commit -m "Pipeline Prefect"

## Démarrer sur le Mac de démonstration

Dans chaque terminal, commencer dans le dossier TP-Prefect et charger les variables
du fichier local `.env.local` (non versionné, il contient aussi le secret du webhook) :

    source .env.local

Il définit les variables suivantes :

    source ../ml_project/.venv-prefect/bin/activate
    export MLOPS_DATA="$(cd ../ml_project && pwd)/Churn_Modelling.csv"
    export MLOPS_REPO="git@github.com:ramizairi/TP-Prefect.git"
    export PREFECT_API_URL=http://127.0.0.1:4200/api
    export PREFECT_HOME="$PWD/.prefect-local"
    export MLOPS_ARTIFACTS="$PWD/artifacts"

Sur une autre installation, adapter le chemin de l'environnement et du CSV.
MLOPS_REPO accepte aussi une URL Git distante. Pour un dépôt privé, configurer
l’accès Git de la machine sans écrire de jeton dans l’URL.
Le runner charge les définitions des flows installées localement. Après une
modification de ces définitions, mettre le clone du runner à jour et relancer son
script. À chaque exécution, la première tâche clone le dépôt pour récupérer le
module ML, les fichiers à contrôler, les tests et les dépendances.

1. Terminal 1 — lancer le service local.

       prefect server start --host 127.0.0.1

2. Terminal 2 — enregistrer les sept déploiements et garder le runner actif.

       python deploiement_prefect.py

3. Terminal 3 — vérifier les déploiements et lancer le pipeline.

       prefect deployment ls
       prefect deployment run all/ml-pipeline-all
       prefect deployment run predict/ml-pipeline-predict

Attendre la fin de all avant la première prédiction. Ouvrir http://127.0.0.1:4200
pour consulter les tâches, les journaux et les prochaines exécutions. La machine,
le serveur et le runner doivent rester disponibles aux horaires prévus.
Le runner traite une exécution à la fois pour partager le dossier artifacts.
clean efface uniquement les trois artefacts générés. Exécuter all ou train après clean.

Pour lancer directement un flow ou vérifier les tests sans attendre la planification :

    python pipeline_prefect.py --flow all
    python -m pytest -q

## Relier un dépôt GitHub

Créer ou choisir un dépôt GitHub, pousser uniquement les fichiers suivis, puis
définir MLOPS_REPO sur son URL et redémarrer le runner. Configurer un secret
aléatoire identique dans le récepteur et dans les paramètres du webhook GitHub.
Sous zsh, saisir le secret sans l’inscrire dans l’historique :

    read -rs 'GITHUB_WEBHOOK_SECRET?Secret du webhook : '
    export GITHUB_WEBHOOK_SECRET
    python -m uvicorn webhook:app --host 127.0.0.1 --port 8000

Dans un autre terminal, lancer ngrok http 8000. Dans Settings → Webhooks du dépôt,
renseigner l’URL HTTPS du tunnel suivie de /github, le type application/json,
le même secret et l’événement push. Garder la vérification SSL activée.
Un push signé doit produire une livraison HTTP 200 avec un run_id. Retrouver
cette exécution sous code/ml-pipeline-code dans Prefect. Une signature incorrecte
renvoie 403. Arrêter ngrok à la fin de la démonstration.

## Contenu du ZIP

Le jeu de données du cours, les modèles, les secrets, les environnements Python
et la base locale de Prefect sont exclus. Les douze cas normal/limite couvrent
les six fonctions de model_pipeline.py. Un test supplémentaire vérifie que
l’évaluation réutilise le scaler enregistré pendant l’entraînement.
