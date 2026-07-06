# Real Estate Price Prediction System

Production-style data science capstone for predicting real estate prices with a machine learning pipeline, FastAPI backend, Streamlit dashboard, Docker deployment, monitoring hooks, tests, and documentation.

## Features

- End-to-end ML training pipeline with preprocessing and model comparison
- FastAPI prediction service with health, metrics, single prediction, and batch prediction endpoints
- Streamlit user dashboard for interactive predictions
- Prometheus metrics for request count, latency, and errors
- Docker and Docker Compose support
- Automated tests for API and model input validation
- CI workflow for linting and tests

## Project Structure

```text
real-estate-price-prediction-system/
├── backend/
│   ├── app/
│   │   ├── main.py
│   │   ├── schemas.py
│   │   ├── services.py
│   │   └── settings.py
│   └── Dockerfile
├── frontend/
│   ├── streamlit_app.py
│   └── Dockerfile
├── ml_pipeline/
│   ├── data.py
│   ├── train.py
│   └── evaluate.py
├── monitoring/
│   └── prometheus.yml
├── tests/
│   ├── test_api.py
│   └── test_training.py
├── docs/
│   ├── API.md
│   ├── DEPLOYMENT.md
│   └── SYSTEM_DESIGN.md
├── scripts/
│   └── train_model.ps1
├── .github/workflows/ci.yml
├── docker-compose.yml
├── requirements.txt
└── pyproject.toml
```

## Quick Start

Create a virtual environment and install dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Train the model:

```bash
python -m ml_pipeline.train
```

Run the API:

```bash
uvicorn backend.app.main:app --reload --host 0.0.0.0 --port 8000
```

Run the dashboard in another terminal:

```bash
streamlit run frontend/streamlit_app.py
```

Open:

- API docs: http://localhost:8000/docs
- Dashboard: http://localhost:8501
- Metrics: http://localhost:8000/metrics

## Docker

```bash
docker compose up --build
```

## Example Prediction

```bash
curl -X POST http://localhost:8000/api/v1/predict ^
  -H "Content-Type: application/json" ^
  -d "{\"area\":1200,\"bedrooms\":3,\"bathrooms\":2,\"age\":5,\"location\":\"Bangalore\",\"property_type\":\"Apartment\",\"floor\":4,\"facing\":\"East\"}"
```

## Model

The training pipeline compares: