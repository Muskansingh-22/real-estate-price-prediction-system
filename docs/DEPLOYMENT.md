# Deployment Guide

## Local Deployment

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m ml_pipeline.train
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000
```

Run the dashboard:

```bash
streamlit run frontend/streamlit_app.py
```

## Docker Deployment

```bash
docker compose up --build
```

Services:

- API: http://localhost:8000
- Dashboard: http://localhost:8501
- Prometheus: http://localhost:9090

## Production Notes

- Store trained models in a versioned object store such as S3, Azure Blob Storage, or GCS.
- Add authentication before exposing write or batch endpoints publicly.
- Configure alerts for API error rate, prediction latency, and model drift.
- Schedule model retraining with Airflow, Prefect, GitHub Actions, or a cloud scheduler.