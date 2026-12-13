import json
import os
import subprocess

import yaml
import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

MODEL_NAME = "walmart-sales-forecaster"


def get_data_hash():
    with open("dvc.lock") as f:
        lock = yaml.safe_load(f)
    return lock["stages"]["prepare"]["outs"][0]["md5"]


def get_production_wmae(client):
    try:
        prod = client.get_model_version_by_alias(MODEL_NAME, "production")
        return float(prod.tags["wmae"]), prod.version
    except MlflowException:
        return None, None


def set_github_output(staging):
    path = os.getenv("GITHUB_OUTPUT")
    if path:
        with open(path, "a") as f:
            f.write(f"staging={str(staging).lower()}\n")


def main():
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    client = MlflowClient()

    run_info = json.load(open("run_info.json"))
    new_wmae = json.load(open("metrics.json"))["wmae"]
    git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()

    mv = mlflow.register_model(run_info["model_uri"], MODEL_NAME)
    client.set_model_version_tag(MODEL_NAME, mv.version, "wmae", f"{new_wmae:.2f}")
    client.set_model_version_tag(MODEL_NAME, mv.version, "git_commit", git_commit)
    client.set_model_version_tag(MODEL_NAME, mv.version, "data_md5", get_data_hash())

    prod_wmae, prod_version = get_production_wmae(client)
    print(f"Versión registrada: {mv.version} (WMAE {new_wmae:,.2f})")

    if prod_wmae is None or new_wmae < prod_wmae:
        client.set_registered_model_alias(MODEL_NAME, "staging", mv.version)
        ref = "sin modelo en producción" if prod_wmae is None else f"producción v{prod_version}: {prod_wmae:,.2f}"
        print(f"Mejora al modelo actual ({ref}). Alias 'staging' asignado.")
        set_github_output(True)
    else:
        print(f"No mejora a producción v{prod_version} ({prod_wmae:,.2f}). Queda registrada sin alias.")
        set_github_output(False)


if __name__ == "__main__":
    main()

