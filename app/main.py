from fastapi import FastAPI, HTTPException

from app.schemas import PredictionRequest, PredictionResponse
from ml.src.predicate import ModelNotFoundError, load_model, predict

app = FastAPI(title="Churn Prediction API", version="1.0.0")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ready")
def ready():
    try:
        load_model()
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Model is unavailable") from exc
    return {"status": "ready"}


@app.post("/predict", response_model=PredictionResponse)
def predict_churn(request: PredictionRequest):
    try:
        predictions = predict([record.model_dump() for record in request.records])
    except ModelNotFoundError as exc:
        raise HTTPException(status_code=503, detail="Model is unavailable") from exc
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"predictions": predictions}
