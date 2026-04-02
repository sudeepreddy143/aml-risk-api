from __future__ import annotations

import os
from pathlib import Path

import joblib
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = "models/model.pkl"


def _model_path() -> Path:
    raw = os.environ.get("FRAUD_MODEL_PATH", MODEL_PATH)
    path = Path(raw)
    return path if path.is_absolute() else PROJECT_ROOT / path


class FraudModel:
    def __init__(self) -> None:
        self._bundle: dict | None = None

    def load(self) -> None:
        path = _model_path()
        if not path.is_file():
            raise FileNotFoundError(
                f"Model not found at {path}. Run: python app/train.py (from project root)"
            )
        self._bundle = joblib.load(path)

    @property
    def loaded(self) -> bool:
        return self._bundle is not None

    def predict_proba(self, features: np.ndarray) -> tuple[float, float]:
        if self._bundle is None:
            raise RuntimeError("Model not loaded")
        scaler = self._bundle["scaler"]
        clf = self._bundle["classifier"]
        threshold = float(self._bundle.get("threshold", 0.5))
        x = scaler.transform(features.reshape(1, -1))
        proba = float(clf.predict_proba(x)[0, 1])
        return proba, threshold


fraud_model = FraudModel()
