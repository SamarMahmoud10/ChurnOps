<div align="center">

# ChurnOps

### End-to-end customer churn prediction with a containerized FastAPI inference service and automated CI/CD.

[![CI](https://github.com/SamarMahmoud10/ChurnOps/actions/workflows/ci.yml/badge.svg)](https://github.com/SamarMahmoud10/ChurnOps/actions/workflows/ci.yml)
[![Publish Docker Image](https://github.com/SamarMahmoud10/ChurnOps/actions/workflows/publish-image.yml/badge.svg)](https://github.com/SamarMahmoud10/ChurnOps/actions/workflows/publish-image.yml)
[![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Docker](https://img.shields.io/badge/Container-Docker-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)
[![GHCR](https://img.shields.io/badge/Registry-GHCR-2088FF?logo=github&logoColor=white)](https://github.com/users/SamarMahmoud10/packages/container/package/churnops)
[![Railway](https://img.shields.io/badge/Deployment-Railway-8B5CF6?logo=railway&logoColor=white)](https://railway.app/)

**[Live API](https://churnops-production.up.railway.app/)** · **[Interactive API Docs](https://churnops-production.up.railway.app/docs)** · **[Docker Image](https://github.com/users/SamarMahmoud10/packages/container/package/churnops)**

</div>

---

## Overview

ChurnOps is a customer churn prediction project built around a scikit-learn machine learning pipeline and a FastAPI inference service.

The project covers the main steps required to take a trained ML model beyond experimentation: data preparation, model training and evaluation, API-based inference, containerization, automated checks, container image publishing, and cloud deployment.

The API is deployed on Railway, while Docker images are published to GitHub Container Registry (GHCR).

## System Architecture

```mermaid
flowchart TD
    A["Telco Customer Churn Dataset<br/>data/raw"] --> B["Data Processing<br/>ml/src"]
    B --> C["Model Training"]
    C --> D["Model Evaluation"]
    D --> E["Trained Model Artifact<br/>ml/models"]

    E --> F["FastAPI Application<br/>app/"]
    F --> G["Docker Image"]
    G --> H["Railway Deployment"]
    H --> I["Live Prediction API<br/>/predict"]

    J["GitHub Repository"] --> K["GitHub Actions"]
    K --> L["CI Workflow<br/>Tests"]
    K --> M["Image Publishing Workflow"]
    M --> N["GitHub Container Registry<br/>GHCR"]
    N --> H
```

### Workflow

1. **Data and ML pipeline:** The raw customer churn dataset is used by the ML source modules for data handling, preprocessing, training, evaluation, and prediction.
2. **Model artifact:** The trained model is stored under `ml/models/` and is used by the API for inference.
3. **API layer:** FastAPI exposes endpoints for health checks, readiness checks, and customer churn predictions.
4. **Containerization:** Docker packages the application and its model artifact into a container image. Docker Compose provides a local container workflow.
5. **Continuous integration:** GitHub Actions runs the project's CI workflow.
6. **Image publishing:** A separate GitHub Actions workflow publishes the container image to GHCR.
7. **Deployment:** The container image is deployed on Railway and exposed through the public API URL.

## Tech Stack

| Area | Tools | Purpose |
|---|---|---|
| ML & Data | Python, scikit-learn, Pandas | Data processing and model development |
| Backend & API | FastAPI, Pydantic, Uvicorn | Prediction API and request/response validation |
| Testing | Pytest | Unit and integration tests |
| Containerization | Docker, Docker Compose | Consistent application packaging and local execution |
| CI/CD | GitHub Actions | Automated CI and image publishing workflows |
| Container Registry | GitHub Container Registry (GHCR) | Hosting versioned Docker images |
| Cloud Deployment | Railway | Hosting the containerized API |

## Project Structure

```text
ChurnOps/
├── .github/
│   └── workflows/
│       ├── ci.yml                 # Continuous integration workflow
│       └── publish-image.yml      # Build and publish container image
│
├── app/
│   ├── __init__.py
│   ├── main.py                    # FastAPI application and endpoints
│   └── schemas.py                 # API request/response schemas
│
├── data/
│   └── raw/
│       └── Telco-Customer-Churn.csv
│
├── ml/
│   ├── models/                    # Trained model artifacts
│   ├── src/
│   │   ├── config.py              # ML configuration
│   │   ├── data.py                # Data loading
│   │   ├── preprocess.py          # Data preprocessing
│   │   ├── train.py               # Model training
│   │   ├── evaluate.py            # Model evaluation
│   │   └── predict.py             # Prediction logic
│   └── tests/
│       ├── conftest.py
│       ├── test_config.py
│       ├── test_data.py
│       ├── test_evaluate.py
│       ├── test_predict.py
│       └── test_preprocess.py
│
├── tests/
│   └── integration/
│
├── .dockerignore
├── .gitignore
├── .python-version
├── Dockerfile
├── compose.yaml
├── requirements.txt
└── README.md
```

## API Reference

The deployed API provides interactive documentation through Swagger UI.

**Base URL:** `https://churnops-production.up.railway.app`

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Checks whether the API process is responding |
| `GET` | `/ready` | Checks whether the ML model is available for inference |
| `POST` | `/predict` | Returns churn predictions for submitted customer records |
| `GET` | `/docs` | Interactive Swagger / OpenAPI documentation |

### Prediction Request

The `/predict` endpoint accepts a `records` array containing customer feature objects.

Example request structure:

```json
{
  "records": [
    {
      "gender": "Female",
      "SeniorCitizen": 0,
      "Partner": "Yes",
      "Dependents": "No",
      "tenure": 12,
      "PhoneService": "Yes",
      "MultipleLines": "No",
      "InternetService": "DSL",
      "OnlineSecurity": "Yes",
      "OnlineBackup": "No",
      "DeviceProtection": "No",
      "TechSupport": "No",
      "StreamingTV": "No",
      "StreamingMovies": "No",
      "Contract": "Month-to-month",
      "PaperlessBilling": "Yes",
      "PaymentMethod": "Electronic check",
      "MonthlyCharges": 70.5,
      "TotalCharges": 846.0
    }
  ]
}
```

Try it with curl:

```bash
curl -X POST "https://churnops-production.up.railway.app/predict" \
  -H "Content-Type: application/json" \
  -d @request.json
```

The endpoint returns a `predictions` array. For the exact response schema and an executable request, use the deployed [Swagger UI](https://churnops-production.up.railway.app/docs).

## Run Locally

### Prerequisites

- Python 3.11
- Docker and Docker Compose (for container-based execution)
- Git

### Option 1: Run with Python

Clone the repository:

```bash
git clone https://github.com/SamarMahmoud10/ChurnOps.git
cd ChurnOps
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Linux / macOS:

```bash
source .venv/bin/activate
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Train the model:

```bash
python -m ml.src.train
```

Start the API:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Open the API documentation:

```text
http://localhost:8000/docs
```

### Option 2: Run with Docker Compose

Build and start the service:

```bash
docker compose up --build
```

The API will be available at:

```text
http://localhost:8000
```

To stop the service:

```bash
docker compose down
```

### Option 3: Run the Published GHCR Image

Pull the published image:

```bash
docker pull ghcr.io/samarmahmoud10/churnops:sha-581876a
```

Run the container:

```bash
docker run --rm -p 8000:8000 \
  ghcr.io/samarmahmoud10/churnops:sha-581876a
```

Then open:

```text
http://localhost:8000/docs
```

## CI/CD and Deployment

The repository contains two GitHub Actions workflows:

- **`ci.yml`** — continuous integration workflow for project checks and tests.
- **`publish-image.yml`** — container image publishing workflow for GHCR.

The published image is available at:

```text
ghcr.io/samarmahmoud10/churnops
```

A currently shared image tag:

```text
sha-581876a
```

The deployed API is hosted on Railway:

- **Service:** [ChurnOps on Railway](https://churnops-production.up.railway.app/)
- **API documentation:** [Swagger UI](https://churnops-production.up.railway.app/docs)

## Dataset and Model

The project uses the Telco Customer Churn dataset stored at:

```text
data/raw/Telco-Customer-Churn.csv
```

The ML pipeline is implemented with scikit-learn and includes data loading, preprocessing, training, evaluation, and prediction modules.

Model performance metrics are intentionally not stated here; add the measured evaluation results (for example, F1-score or ROC-AUC) once the final evaluation output is available.

---

<div align="center">

Built as a practical project combining machine learning, API development, containerization, and deployment automation.

</div>
