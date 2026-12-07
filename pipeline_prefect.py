"""Flows du TP. Le dépôt, le CSV et les artefacts sont configurables."""

import argparse
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from prefect import flow, task

ROOT = Path(__file__).resolve().parent
FILES = [
    "model_pipeline.py",
    "main.py",
    "pipeline_prefect.py",
    "app.py",
    "streamlit_app.py",
]
DATA = Path(os.environ.get("MLOPS_DATA", ROOT / "Churn_Modelling.csv")).resolve()
ART = Path(os.environ.get("MLOPS_ARTIFACTS", ROOT / "artifacts")).resolve()


@task
def checkout(folder):
    remote = os.environ["MLOPS_REPO"]
    subprocess.run(["git", "clone", "--depth", "1", "--", remote, folder], check=True)


def module(folder):
    spec = importlib.util.spec_from_file_location(
        "tp_ml", Path(folder) / "model_pipeline.py"
    )
    ml = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ml)
    return ml


def command(folder, *args):
    subprocess.run([sys.executable, "-m", *args], cwd=folder, check=True)


@task
def install(folder):
    command(folder, "pip", "install", "-r", "requirements.txt")


@task
def format_code(folder):
    command(folder, "black", *FILES)


@task
def lint(folder):
    command(folder, "ruff", "check", *FILES)


@task
def security(folder):
    command(folder, "bandit", "-q", "-ll", *FILES)


@task
def tests(folder):
    command(folder, "pytest", "-q")


@task
def prepare(folder, training):
    ART.mkdir(parents=True, exist_ok=True)
    # Le scaler de test reste dans le clone jusqu'à la sauvegarde du modèle.
    return module(folder).prepare_data(
        DATA,
        Path(folder) / "scaler.joblib" if training else ART / "scaler.joblib",
        fit_scaler=training,
    )


@task
def train_model(folder, x, y):
    return module(folder).train_model(x, y)


@task
def save(folder, model):
    module(folder).save_model(model, ART / "model.joblib")
    shutil.copyfile(Path(folder) / "scaler.joblib", ART / "scaler.joblib")


@task
def load(folder):
    return module(folder).load_model(ART / "model.joblib")


@task
def evaluate(folder, model, x, y):
    return module(folder).evaluate_model(model, x, y)


@task
def predict(folder, x):
    values = module(folder).predict(x, ART / "model.joblib")
    import numpy as np

    np.savetxt(ART / "predictions.csv", values, fmt="%d", header="Exited", comments="")
    print(f"{len(values)} prédictions enregistrées")


@task
def clean():
    for name in ("model.joblib", "scaler.joblib", "predictions.csv"):
        (ART / name).unlink(missing_ok=True)


def execute(name):
    with TemporaryDirectory(prefix="prefect-tp-") as folder:
        checkout(folder)
        if name in ("install", "all", "code"):
            install(folder)
        if name in ("all", "code"):
            format_code(folder)
            lint(folder)
            security(folder)
            tests(folder)
        if name == "clean":
            clean()
        if name in ("all", "train", "evaluate", "predict"):
            x_train, x_test, y_train, y_test = prepare(folder, name in ("all", "train"))
            if name in ("all", "train"):
                model = train_model(folder, x_train, y_train)
                save(folder, model)
            if name == "evaluate":
                model = load(folder)
            if name in ("all", "evaluate"):
                return evaluate(folder, model, x_test, y_test)
            if name == "predict":
                predict(folder, x_test)


@flow(name="all", log_prints=True)
def all_flow():
    return execute("all")


@flow(name="train", log_prints=True)
def train_flow():
    return execute("train")


@flow(name="predict", log_prints=True)
def predict_flow():
    return execute("predict")


@flow(name="evaluate", log_prints=True)
def evaluate_flow():
    return execute("evaluate")


@flow(name="install", log_prints=True)
def install_flow():
    return execute("install")


@flow(name="clean", log_prints=True)
def clean_flow():
    return execute("clean")


@flow(name="code", log_prints=True)
def code_flow():
    return execute("code")


@task
def serve_api():
    port = os.environ.get("MLOPS_API_PORT", "8000")
    command(ROOT, "uvicorn", "app:app", "--host", "127.0.0.1", "--port", port)


@flow(name="api", log_prints=True)
def api_flow():
    serve_api()


@task
def serve_ui():
    port = os.environ.get("MLOPS_UI_PORT", "8501")
    command(
        ROOT,
        "streamlit",
        "run",
        "streamlit_app.py",
        "--server.port",
        port,
        "--server.headless",
        "true",
    )


@flow(name="ui", log_prints=True)
def ui_flow():
    serve_ui()


FLOWS = {
    f.name: f
    for f in (
        api_flow,
        ui_flow,
        all_flow,
        train_flow,
        predict_flow,
        evaluate_flow,
        install_flow,
        clean_flow,
        code_flow,
    )
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--flow", required=True, choices=[*FLOWS, "entrainement"])
    selected = parser.parse_args().flow
    FLOWS["train" if selected == "entrainement" else selected]()
