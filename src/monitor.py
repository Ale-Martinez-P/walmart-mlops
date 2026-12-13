import json
from pathlib import Path

import numpy as np
import pandas as pd

from predict import build_features

REFERENCE = "data/processed/train_processed.csv"
MONITORED = ["Temperature", "Fuel_Price", "CPI", "Unemployment",
             "MarkDown1", "MarkDown2", "MarkDown3", "MarkDown4", "MarkDown5"]
PSI_THRESHOLD = 0.2          # PSI > 0.2 = cambio significativo
DRIFT_SHARE_THRESHOLD = 0.3  # si deriva el 30 % o más de las variables, se reentrena
OUT = Path("monitoring")


def psi(ref, cur, bins=10):
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        edges = np.array([edges[0] - 1, edges[0], edges[0] + 1])
    edges[0], edges[-1] = -np.inf, np.inf
    ref_pct = np.clip(np.histogram(ref, edges)[0] / len(ref), 1e-6, None)
    cur_pct = np.clip(np.histogram(cur, edges)[0] / len(cur), 1e-6, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def main():
    reference = pd.read_csv(REFERENCE, parse_dates=["Date"])
    current = build_features()

    results = {}
    for col in MONITORED:
        value = psi(reference[col].dropna().values, current[col].dropna().values)
        results[col] = {"psi": round(value, 4), "drift": value > PSI_THRESHOLD}

    drifted = [c for c, r in results.items() if r["drift"]]
    share = len(drifted) / len(MONITORED)
    retrain = share >= DRIFT_SHARE_THRESHOLD

    OUT.mkdir(exist_ok=True)
    report = {"drift_share": round(share, 2), "drifted_columns": drifted,
              "retrain": retrain, "details": results}
    with open(OUT / "drift_report.json", "w") as f:
        json.dump(report, f, indent=2)

    for col, r in results.items():
        print(f"{'DRIFT' if r['drift'] else 'OK   '} {col:<13} PSI={r['psi']:.4f}")
    print(f"\nVariables con drift: {len(drifted)}/{len(MONITORED)} ({share:.0%})")
    print("Se recomienda REENTRENAR el modelo." if retrain else "No es necesario reentrenar.")


if __name__ == "__main__":
    main()