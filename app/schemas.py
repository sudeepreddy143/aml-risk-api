from pydantic import BaseModel, Field


class TransactionFeatures(BaseModel):
    amount: float = Field(..., gt=0, description="Transaction amount")
    hour: int = Field(..., ge=0, le=23, description="Hour of day (0–23)")
    distance_from_home: float = Field(..., ge=0, description="Km from home")
    repeat_retailer: int = Field(..., ge=0, le=1)
    used_chip: int = Field(..., ge=0, le=1)
    online_order: int = Field(..., ge=0, le=1)


class FraudPrediction(BaseModel):
    fraud_probability: float
    is_fraud: bool
    threshold: float
