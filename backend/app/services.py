from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import joblib
import pandas as pd

from backend.app.schemas import PredictionResponse, PropertyRequest


class ModelNotReadyError(RuntimeError):
    pass


class PricePredictionService:
    def __init__(self, model_path: Path):
        self.model_path = model_path
        self.model = None
        self.model_version = "1.0.0"

    def load(self) -> None:
        if not self.model_path.exists():
            raise ModelNotReadyError(
                f"Model not found at {self.model_path}. Run: python -m ml_pipeline.train"
            )
        payload = joblib.load(self.model_path)
        self.model = payload["model"]
        self.model_version = payload.get("version", self.model_version)

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    def predict(self, request: PropertyRequest) -> PredictionResponse:
        if self.model is None:
            self.load()

        input_frame = pd.DataFrame([request.model_dump()])
        prediction = float(self.model.predict(input_frame)[0])
        prediction = max(prediction, 0.0)
        margin = max(prediction * 0.10, 100000.0)

        return PredictionResponse(
            prediction_id=uuid4(),
            timestamp=datetime.now(timezone.utc),
            predicted_price=round(prediction, 2),
            currency="INR",
            confidence_interval={
                "lower_bound": round(prediction - margin, 2),
                "upper_bound": round(prediction + margin, 2),
            },
            model_version=self.model_version,
            metadata={
                "area_sqft": request.area,
                "location": request.location,
                "property_type": request.property_type,
            },
        )