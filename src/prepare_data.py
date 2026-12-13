import pandas as pd
from pathlib import Path

RAW = Path("data/raw")
PROCESSED = Path("data/processed")


def load_data():
    train = pd.read_csv(RAW / "train.csv", parse_dates=["Date"])
    features = pd.read_csv(RAW / "features.csv", parse_dates=["Date"])
    stores = pd.read_csv(RAW / "stores.csv")
    return train, features, stores


def merge_data(train, features, stores):
    df = train.merge(stores, on="Store", how="left")
    df = df.merge(features.drop(columns="IsHoliday"), on=["Store", "Date"], how="left")
    return df


def clean_data(df):
    markdowns = [f"MarkDown{i}" for i in range(1, 6)]
    df[markdowns] = df[markdowns].fillna(0)
    df = df.sort_values(["Store", "Date"])
    df[["CPI", "Unemployment"]] = df.groupby("Store")[["CPI", "Unemployment"]].ffill()
    return df


def create_features(df):
    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["Week"] = df["Date"].dt.isocalendar().week.astype(int)
    df["IsHoliday"] = df["IsHoliday"].astype(int)
    df["Type"] = df["Type"].map({"A": 0, "B": 1, "C": 2})

    # Ventas de la misma semana del año anterior
    last_year = df[["Store", "Dept", "Date", "Weekly_Sales"]].copy()
    last_year["Date"] = last_year["Date"] + pd.Timedelta(weeks=52)
    last_year = last_year.rename(columns={"Weekly_Sales": "Lag_52"})
    df = df.merge(last_year, on=["Store", "Dept", "Date"], how="left")
    return df


def main():
    PROCESSED.mkdir(parents=True, exist_ok=True)
    train, features, stores = load_data()
    df = merge_data(train, features, stores)
    df = clean_data(df)
    df = create_features(df)
    df.to_csv(PROCESSED / "train_processed.csv", index=False)
    print(f"Datos procesados: {df.shape[0]} filas, {df.shape[1]} columnas")


if __name__ == "__main__":
    main()