from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from src.clustering import assign_personas
from src.config import MODELS_DIR, RFM_FEATURES
from src.rfm import prepare_rfm_features


def load_pipeline(model_path: str | Path = MODELS_DIR / "rfm_kmeans_pipeline.joblib"):
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}. Train the model first using: python -m src.train_model --sample"
        )
    return joblib.load(model_path)


def predict_segments(rfm: pd.DataFrame, model_path: str | Path = MODELS_DIR / "rfm_kmeans_pipeline.joblib") -> pd.DataFrame:
    missing = set(RFM_FEATURES).difference(rfm.columns)
    if missing:
        raise ValueError(f"Missing RFM columns: {sorted(missing)}")

    pipeline = load_pipeline(model_path)
    features = prepare_rfm_features(rfm)
    labels = pipeline.predict(features)
    output = rfm.copy()
    output["Cluster"] = labels
    return assign_personas(output)
