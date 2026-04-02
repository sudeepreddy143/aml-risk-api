from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, HTTPException

from app.model import fraud_model
from app.schemas import FraudPrediction, TransactionFeatures

FEATURE_ORDER = [
    "amount",
    "hour",
    "distance_from_home",
    "repeat_retailer",
    "used_chip",
    "online_order",
]


@asynccontextmanager
async def lifespan(app: FastAPI):
    fraud_model.load()
    yield


app = FastAPI(title="Fraud Detection API", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": fraud_model.loaded}


@app.post("/predict", response_model=FraudPrediction)
def predict(body: TransactionFeatures):
    if not fraud_model.loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")
    vec = np.array(
        [getattr(body, name) for name in FEATURE_ORDER], dtype=np.float64
    )
    proba, threshold = fraud_model.predict_proba(vec)
    return FraudPrediction(
        fraud_probability=round(proba, 6),
        is_fraud=proba >= threshold,
        threshold=threshold,
    )
