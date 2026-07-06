from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field, field_validator


Location = Literal["Bangalore", "Mumbai", "Delhi", "Hyderabad", "Pune", "Chennai"]
PropertyType = Literal["Apartment", "Villa", "Independent House", "Studio"]
Facing = Literal["East", "West", "North", "South", "North-East", "South-West"]


class PropertyRequest(BaseModel):
    area: float = Field(..., gt=100, le=20000, description="Built-up area in square feet")
    bedrooms: int = Field(..., ge=1, le=10)
    bathrooms: int = Field(..., ge=1, le=10)
    age: int = Field(..., ge=0, le=100, description="Property age in years")
    location: Location
    property_type: PropertyType
    floor: int = Field(1, ge=0, le=80)
    facing: Facing = "East"
    amenities_score: float = Field(5.0, ge=0, le=10)

    @field_validator("bathrooms")
    @classmethod
    def bathrooms_should_be_reasonable(cls, value: int, info):
        bedrooms = info.data.get("bedrooms")
        if bedrooms is not None and value > bedrooms + 2:
            raise ValueError("Bathrooms cannot exceed bedrooms by more than 2")
        return value


class PredictionInterval(BaseModel):
    lower_bound: float
    upper_bound: float


class PredictionResponse(BaseModel):
    prediction_id: UUID
    timestamp: datetime
    predicted_price: float
    currency: str
    confidence_interval: PredictionInterval
    model_version: str
    metadata: dict


class HealthResponse(BaseModel):
    status: str
    app_name: str
    version: str
    model_loaded: bool


class BatchPredictionRequest(BaseModel):
    properties: list[PropertyRequest] = Field(..., min_length=1, max_length=100)