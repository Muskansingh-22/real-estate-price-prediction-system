from ml_pipeline.data import generate_synthetic_house_data
from ml_pipeline.train import TARGET, train


def test_synthetic_data_has_expected_columns():
    data = generate_synthetic_house_data(rows=50)
    expected = {
        "area",
        "bedrooms",
        "bathrooms",
        "age",
        "location",
        "property_type",
        "floor",
        "facing",
        "amenities_score",
        "price",
    }
    assert expected.issubset(data.columns)
    assert data[TARGET].min() > 0


def test_train_creates_payload(tmp_path):
    output_path = tmp_path / "model.joblib"
    payload = train(output_path=output_path)
    assert output_path.exists()
    assert payload["best_model"]
    assert payload["metrics"][0]["r2"] > 0.70