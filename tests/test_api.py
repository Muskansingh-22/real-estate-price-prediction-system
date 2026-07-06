from fastapi.testclient import TestClient

from backend.app.main import app, prediction_service
from ml_pipeline.train import train


def test_health_endpoint():
    client = TestClient(app)
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_prediction_endpoint(tmp_path):
    model_path = tmp_path / "model.joblib"
    train(output_path=model_path)
    prediction_service.model_path = model_path
    prediction_service.load()

    client = TestClient(app)
    response = client.post(
        "/api/v1/predict",
        json={
            "area": 1200,
            "bedrooms": 3,
            "bathrooms": 2,
            "age": 5,
            "location": "Bangalore",
            "property_type": "Apartment",
            "floor": 4,
            "facing": "East",
            "amenities_score": 6.5,
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["predicted_price"] > 0
    assert body["currency"] == "INR"


def test_invalid_area_rejected():
    client = TestClient(app)
    response = client.post(
        "/api/v1/predict",
        json={
            "area": -1,
            "bedrooms": 3,
            "bathrooms": 2,
            "age": 5,
            "location": "Bangalore",
            "property_type": "Apartment",
        },
    )
    assert response.status_code == 422