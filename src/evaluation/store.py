import pickle
from pathlib import Path

import pandas as pd

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"


def save_model(name, model, forecasts=None):
    """Save to models/<name>.pkl and the test forecasts to models/forecasts/<name>.csv."""
    (MODELS_DIR / "forecasts").mkdir(parents=True, exist_ok=True)
    with open(MODELS_DIR / f"{name}.pkl", "wb") as f:
        pickle.dump(model, f)
    if forecasts is not None:
        forecasts.to_csv(MODELS_DIR / "forecasts" / f"{name}.csv", index_label="date")
    print(f"saved {name} to {MODELS_DIR.name}")


def load_model(name):
    with open(MODELS_DIR / f"{name}.pkl", "rb") as f:
        return pickle.load(f)


def load_forecasts(name):
    return pd.read_csv(MODELS_DIR / "forecasts" / f"{name}.csv", index_col="date", parse_dates=["date"])
