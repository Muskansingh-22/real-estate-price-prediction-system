# System Design

## Architecture

The system has four layers:

1. Data layer: loads a CSV dataset or generates realistic fallback data.
2. ML layer: preprocesses numeric and categorical features, compares multiple regressors, and saves the best model.
3. API layer: exposes prediction, batch prediction, health, and metrics endpoints.
4. Dashboard layer: provides a Streamlit interface for business users.

## Model Drift Strategy

Track these signals in production:

- Input feature distribution changes by location, area, property type, and property age
- Prediction distribution shifts by city
- Actual sale price vs predicted price when labels become available
- Rolling MAE and MAPE by market segment

Retrain when drift exceeds agreed thresholds or when validation error rises above the SLA.

## Security

- Validate all inputs with Pydantic.
- Add API authentication for production.
- Avoid logging personally identifiable information.
- Keep model artifacts and datasets versioned and access controlled.

## Business Impact

The model reduces manual valuation time, gives real estate teams a consistent pricing benchmark, and supports batch property portfolio analysis.