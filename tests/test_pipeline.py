import numpy as np
import pandas as pd

from prepare_data import clean_data, create_features
from train import wmae, temporal_split
from monitor import psi


def make_df(weeks=60):
    dates = pd.date_range("2010-02-05", periods=weeks, freq="W-FRI")
    df = pd.DataFrame({
        "Store": 1, "Dept": 1, "Date": dates,
        "Weekly_Sales": np.arange(weeks, dtype=float),
        "IsHoliday": False, "Type": "A", "Size": 150000,
        "Temperature": 50.0, "Fuel_Price": 3.0,
        "CPI": [210.0] + [np.nan] * (weeks - 1),
        "Unemployment": [8.0] + [np.nan] * (weeks - 1),
    })
    for i in range(1, 6):
        df[f"MarkDown{i}"] = np.nan
    return df


def test_clean_data_rellena_markdowns_y_variables_economicas():
    df = clean_data(make_df())
    assert (df[[f"MarkDown{i}" for i in range(1, 6)]] == 0).all().all()
    assert df["CPI"].notna().all()
    assert df["Unemployment"].notna().all()


def test_lag_52_toma_la_misma_semana_del_anio_anterior():
    df = create_features(clean_data(make_df())).sort_values("Date").reset_index(drop=True)
    assert df.loc[:51, "Lag_52"].isna().all()
    assert df.loc[52, "Lag_52"] == df.loc[0, "Weekly_Sales"]


def test_create_features_codifica_tipo_y_festivo():
    df = create_features(clean_data(make_df()))
    assert set(df["Type"]) == {0}
    assert df["IsHoliday"].dtype.kind == "i"


def test_wmae_pondera_cinco_veces_los_festivos():
    y_true = np.array([100.0, 100.0])
    y_pred = np.array([90.0, 100.0])
    is_holiday = np.array([1, 0])
    assert np.isclose(wmae(y_true, y_pred, is_holiday), 50 / 6)


def test_split_temporal_no_mezcla_pasado_y_futuro():
    train, valid = temporal_split(make_df(20))
    assert valid["Date"].nunique() == 8
    assert train["Date"].max() < valid["Date"].min()


def test_psi_detecta_drift_solo_cuando_cambia_la_distribucion():
    rng = np.random.default_rng(42)
    ref = rng.normal(0, 1, 10000)
    assert psi(ref, rng.normal(0, 1, 10000)) < 0.1
    assert psi(ref, rng.normal(3, 1, 10000)) > 0.2