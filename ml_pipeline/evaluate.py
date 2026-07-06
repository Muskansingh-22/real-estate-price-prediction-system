import joblib
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score
from sklearn.model_selection import train_test_split

from ml_pipeline.data import load_house_data
from ml_pipeline.train import TARGET


def evaluate(model_path: str = "models/production_model.joblib") -> dict[str, float]:
    payload = joblib.load(model_path)
    model = payload["model"]
    data = load_house_data()
    X = data.drop(columns=[TARGET])
    y = data[TARGET]
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    predictions = model.predict(X_test)
    return {
        "mae": float(mean_absolute_error(y_test, predictions)),
        "mape": float(mean_absolute_percentage_error(y_test, predictions)),
        "r2": float(r2_score(y_test, predictions)),
    }


if __name__ == "__main__":
    print(evaluate())