import json
import sys
import os
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
import mlflow
import mlflow.lightgbm

DATA = "data/processed/train_processed.csv"
VALID_WEEKS = 8
TARGET = "Weekly_Sales"
CATEGORICAL = ["Store", "Dept", "Type"]
PARAMS = {
    "objective": "regression_l1",
    "n_estimators": 800,
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_child_samples": 20,
    "random_state": 42,
    "verbose": -1,
}


def wmae(y_true, y_pred, is_holiday):
    weights = np.where(is_holiday == 1, 5, 1)
    return np.sum(weights * np.abs(y_true - y_pred)) / np.sum(weights)


def temporal_split(df):
    cutoff = df["Date"].sort_values().unique()[-VALID_WEEKS]
    return df[df["Date"] < cutoff], df[df["Date"] >= cutoff]


def main():
    df = pd.read_csv(DATA, parse_dates=["Date"])
    train, valid = temporal_split(df)
    features = [c for c in df.columns if c not in ("Date", TARGET)]

    # Modelo base: ventas del año anterior (o la media de la tienda-departamento)
    dept_mean = train.groupby(["Store", "Dept"])[TARGET].mean().rename("dept_mean")
    valid = valid.join(dept_mean, on=["Store", "Dept"])
    baseline_pred = valid["Lag_52"].fillna(valid["dept_mean"]).fillna(0)
    baseline_wmae = wmae(valid[TARGET], baseline_pred, valid["IsHoliday"])

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    #mlflow.set_experiment("walmart-sales-forecasting")
    experiment = "walmart-sales-forecasting"
    artifact_location = os.getenv("MLFLOW_ARTIFACT_LOCATION")
    if artifact_location and mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment, artifact_location=artifact_location)
    mlflow.set_experiment(experiment)

    with mlflow.start_run() as run:
        model = lgb.LGBMRegressor(**PARAMS)
        model.fit(train[features], train[TARGET], categorical_feature=CATEGORICAL)

        pred = model.predict(valid[features])
        model_wmae = wmae(valid[TARGET], pred, valid["IsHoliday"])

        mlflow.log_params(PARAMS)
        mlflow.log_param("valid_weeks", VALID_WEEKS)
        mlflow.log_metric("wmae", model_wmae)
        mlflow.log_metric("baseline_wmae", baseline_wmae)
        model_info = mlflow.lightgbm.log_model(model, name="model")

        Path("models").mkdir(exist_ok=True)
        model.booster_.save_model("models/model.txt")
        with open("metrics.json", "w") as f:
            json.dump({"wmae": model_wmae, "baseline_wmae": baseline_wmae}, f, indent=2)
        with open("run_info.json", "w") as f:
            json.dump({"run_id": run.info.run_id, "model_uri": model_info.model_uri}, f, indent=2)

    print(f"WMAE modelo:      {model_wmae:,.2f}")
    print(f"WMAE modelo base: {baseline_wmae:,.2f}")

    if model_wmae >= baseline_wmae:
        print("\nEl modelo no mejora al modelo base: no avanza.")
        sys.exit(1)
    print("\nEl modelo supera al modelo base: listo para registrarse.")


if __name__ == "__main__":
    main()