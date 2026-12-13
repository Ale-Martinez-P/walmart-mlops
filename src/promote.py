import sys

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

MODEL_NAME = "walmart-sales-forecaster"


def get_alias(client, alias):
    try:
        return client.get_model_version_by_alias(MODEL_NAME, alias)
    except MlflowException:
        return None


def main():
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    client = MlflowClient()

    staging = get_alias(client, "staging")
    if staging is None:
        print("No hay ningún modelo en staging para promover.")
        sys.exit(1)

    current = get_alias(client, "production")
    if current is not None:
        client.set_registered_model_alias(MODEL_NAME, "previous", current.version)

    client.set_registered_model_alias(MODEL_NAME, "production", staging.version)
    client.delete_registered_model_alias(MODEL_NAME, "staging")

    print(f"Versión {staging.version} promovida a producción (WMAE {staging.tags['wmae']}).")
    if current is not None:
        print(f"Versión {current.version} guardada como 'previous' para rollback.")


if __name__ == "__main__":
    main()