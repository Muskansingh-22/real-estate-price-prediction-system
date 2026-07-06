# API Reference

## `GET /api/v1/health`

Returns service status and whether the model is loaded.

## `POST /api/v1/predict`

Request:

```json
{
  "area": 1200,
  "bedrooms": 3,
  "bathrooms": 2,
  "age": 5,
  "location": "Bangalore",
  "property_type": "Apartment",
  "floor": 4,
  "facing": "East",
  "amenities_score": 6.5
}
```

Response:

```json
{
  "prediction_id": "uuid",
  "timestamp": "2026-07-05T15:30:00Z",
  "predicted_price": 15100000,
  "currency": "INR",
  "confidence_interval": {
    "lower_bound": 13590000,
    "upper_bound": 16610000
  },
  "model_version": "1.0.0",
  "metadata": {
    "area_sqft": 1200,
    "location": "Bangalore",
    "property_type": "Apartment"
  }
}
```

## `POST /api/v1/batch`

Accepts up to 100 property records.

## `GET /metrics`

Prometheus-compatible metrics endpoint.