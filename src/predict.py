from datetime import date
from pathlib import Path

import pandas as pd
import mlflow
import mlflow.lightgbm
from mlflow import MlflowClient

from prepare_data import RAW, merge_data, clean_data, create_features

MODEL_NAME = "walmart-sales-forecaster"
OUT = Path("predictions")


def build_features():
    train = pd.read_csv(RAW / "train.csv", parse_dates=["Date"])
    test = pd.read_csv(RAW / "test.csv", parse_dates=["Date"])
    features = pd.read_csv(RAW / "features.csv", parse_dates=["Date"])
    stores = pd.read_csv(RAW / "stores.csv")

    # Se une el histórico con las semanas futuras para poder calcular Lag_52
    history = pd.concat([train, test], ignore_index=True)
    df = merge_data(history, features, stores)
    df = clean_data(df)
    df = create_features(df)
    return df[df["Date"].isin(test["Date"].unique())].copy()


def main():
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    version = MlflowClient().get_model_version_by_alias(MODEL_NAME, "production").version
    model = mlflow.lightgbm.load_model(f"models:/{MODEL_NAME}@production")

    df = build_features()
    df["Forecast"] = model.predict(df[model.feature_name_])
    df["model_version"] = version

    OUT.mkdir(exist_ok=True)
    path = OUT / f"forecast_{date.today():%Y%m%d}.csv"
    df[["Store", "Dept", "Date", "IsHoliday", "Forecast", "model_version"]].to_csv(path, index=False)

    print(f"Previsiones generadas con el modelo v{version}: {len(df)} filas")
    print(f"Semanas: {df['Date'].min():%Y-%m-%d} a {df['Date'].max():%Y-%m-%d}")
    print(f"Archivo: {path}")


if __name__ == "__main__":
    main()