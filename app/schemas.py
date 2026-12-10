from typing import Any

from pydantic import BaseModel, ConfigDict


class CustomerRecord(BaseModel):
    model_config = ConfigDict(extra="ignore")

    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float


class PredictionRequest(BaseModel):
    records: list[CustomerRecord]


class Prediction(BaseModel):
    churn_prediction: int
    churn_probability: float | None


class PredictionResponse(BaseModel):
    predictions: list[Prediction]
