# ChurnOps    

Churn prediction project with a scikit-learn training pipeline and a FastAPI inference service. Python 3.11 is the supported runtime.

## Free hosting recommendation

For a first learning deployment, use a **Render Free web service** built from this Dockerfile. Render currently offers free web services, with free-tier limits including sleep after inactivity; the first request after sleep can be delayed. Review the [current Render free instance limitations](https://render.com/docs/free) before deploying. This is suitable for a demo, not an always-on production service. Select the Docker runtime, use this repository as the build context, and configure port detection or `API_PORT` as required by the platform.

## Structure

```text
app/                         FastAPI application and request/response schemas
data/raw/                    Training CSV
ml-folder/ml/src/             ML data, preprocessing, training, evaluation, inference
ml-folder/ml/tests/           ML unit tests
ml-folder/ml/models/          Locally generated model and metrics (ignored by Git)
Dockerfile, compose.yaml       Local container workflow
```

## Local setup and model artifact

```bash
python -m venv .venv
# activate .venv, then:
python -m pip install -r requirements.txt
python -m ml.src.train
uvicorn app.main:app --reload --port 8000
```

Run those commands from the repository root. Training reads `data/raw/Telco-Customer-Churn.csv`, then writes `ml-folder/ml/models/churn_model.pkl` and `metrics.json`. Model files are intentionally ignored by Git. For deployment, train and promote a specific artifact separately, then provide it to the service at `MODEL_PATH`. The local Compose setup mounts the models directory read-only at `/models`.

## API

- `GET /health` checks that the process responds.
- `GET /ready` checks that the model can be loaded.
- `POST /predict` accepts `{ "records": [{ ...customer feature fields... }] }` and returns `{ "predictions": [...] }`.
- `GET /docs` provides the interactive OpenAPI page.

Example payload fields: `gender`, `SeniorCitizen`, `Partner`, `Dependents`, `tenure`, `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`, `Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, and `TotalCharges`.

## Configuration

ML settings include `RAW_DATA_PATH`, `MODEL_PATH`, `METRICS_PATH`, `MODEL_TYPE`, `RANDOM_STATE`, and `TEST_SIZE`. Do not commit credentials in environment files.
