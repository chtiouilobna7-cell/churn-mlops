"""Pipeline Prefect : orchestration du projet churn."""

import argparse
import subprocess
import sys

from prefect import flow, get_run_logger, task

import model_pipeline as mp

TARGET_FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]


def run_cmd(cmd, check=True):
    """Execute une commande et logge la sortie."""
    logger = get_run_logger()
    logger.info("Commande : %s", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.stdout:
        logger.info(result.stdout)
    if result.stderr:
        logger.warning(result.stderr)
    if check and result.returncode != 0:
        raise RuntimeError("Echec : " + " ".join(cmd))
    return result


# ---------- Tasks : projet et environnement ----------
@task(name="Recuperer le projet (git pull)")
def fetch_project():
    run_cmd(["git", "pull", "--ff-only"], check=False)


@task(name="Installer les dependances")
def install_dependencies():
    run_cmd([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])


# ---------- Tasks : suivi du code (3 fichiers seulement) ----------
@task(name="Formatage du code")
def format_code():
    run_cmd([sys.executable, "-m", "black", *TARGET_FILES])


@task(name="Qualite du code")
def check_quality():
    run_cmd([sys.executable, "-m", "flake8", "--max-line-length=100", *TARGET_FILES])


@task(name="Securite du code")
def check_security():
    run_cmd([sys.executable, "-m", "bandit", "-q", "-ll", *TARGET_FILES])


@task(name="Tests unitaires")
def run_tests():
    run_cmd([sys.executable, "-m", "pytest", "test_pipeline.py", "-q"])


# ---------- Tasks : data et modele ----------
@task(name="Preparation des donnees")
def prepare():
    return mp.prepare_data()


@task(name="Entrainement du modele")
def train(x_train, y_train):
    return mp.train_model(x_train, y_train)


@task(name="Sauvegarder le modele")
def save(model):
    mp.save_model(model)


@task(name="Charger le modele")
def load():
    return mp.load_model()


@task(name="Evaluer le modele")
def evaluate(model, x_test, y_test):
    return mp.evaluate_model(model, x_test, y_test)


# ---------- Task : API ----------
@task(name="Lancer FastAPI")
def start_api():
    subprocess.run([sys.executable, "-m", "uvicorn", "app:app", "--reload",
                    "--host", "0.0.0.0", "--port", "8000"], check=True)


# ---------- Flows ----------
@flow(name="install")
def install_flow():
    fetch_project()
    install_dependencies()


@flow(name="code")
def code_flow():
    format_code()
    check_quality()
    check_security()
    run_tests()


@flow(name="train")
def train_flow():
    x_train, x_test, y_train, y_test = prepare()
    model = train(x_train, y_train)
    save(model)


@flow(name="evaluate")
def evaluate_flow():
    x_train, x_test, y_train, y_test = prepare()
    model = load()
    evaluate(model, x_test, y_test)


@flow(name="all")
def all_flow():
    fetch_project()
    install_dependencies()
    code_flow()
    x_train, x_test, y_train, y_test = prepare()
    model = train(x_train, y_train)
    save(model)
    evaluate(model, x_test, y_test)


@flow(name="api")
def api_flow():
    start_api()


FLOWS = {
    "all": all_flow,
    "install": install_flow,
    "code": code_flow,
    "train": train_flow,
    "entrainement": train_flow,
    "evaluate": evaluate_flow,
    "api": api_flow,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline Prefect churn")
    parser.add_argument("--flow", choices=FLOWS.keys(), default="all")
    args = parser.parse_args()
    FLOWS[args.flow]()
