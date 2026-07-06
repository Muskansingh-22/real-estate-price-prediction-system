from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ml_pipeline.data import load_house_data


TARGET = "Price"
NUMERIC_FEATURES = ["Area", "Bedrooms", "Bathrooms", "Age"]
CATEGORICAL_FEATURES = []

def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
        ]
    )


def candidate_models() -> dict[str, object]:
    return {
        "random_forest": RandomForestRegressor(n_estimators=220, random_state=42, n_jobs=-1),
        "gradient_boosting": GradientBoostingRegressor(random_state=42),
        "extra_trees": ExtraTreesRegressor(n_estimators=260, random_state=42, n_jobs=-1),
    }


def train(output_path: str | Path = "models/production_model.joblib") -> dict:
    data = load_house_data()
    X = data.drop(columns=[TARGET])
    y = data[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    results = []
    best_pipeline = None
    best_score = float("-inf")
    best_name = ""

    for name, model in candidate_models().items():
        pipeline = Pipeline([("preprocessor", build_preprocessor()), ("model", model)])
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        mae = mean_absolute_error(y_test, predictions)
        r2 = r2_score(y_test, predictions)
        results.append({"model": name, "mae": float(mae), "r2": float(r2)})

        if r2 > best_score:
            best_score = r2
            best_name = name
            best_pipeline = pipeline

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": best_pipeline,
        "version": "1.0.0",
        "best_model": best_name,
        "metrics": sorted(results, key=lambda item: item["r2"], reverse=True),
        "features": {
            "numeric": NUMERIC_FEATURES,
            "categorical": CATEGORICAL_FEATURES,
        },
    }
    joblib.dump(payload, output_path)
    return payload


if __name__ == "__main__":
    payload = train()
    metrics = pd.DataFrame(payload["metrics"])
    print("Training complete")
    print(metrics.to_string(index=False))
    print(f"Best model: {payload['best_model']}")