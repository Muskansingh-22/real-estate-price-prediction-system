from pathlib import Path

import numpy as np
import pandas as pd


LOCATIONS = ["Bangalore", "Mumbai", "Delhi", "Hyderabad", "Pune", "Chennai"]
PROPERTY_TYPES = ["Apartment", "Villa", "Independent House", "Studio"]
FACINGS = ["East", "West", "North", "South", "North-East", "South-West"]


def generate_synthetic_house_data(rows: int = 1200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    location = rng.choice(LOCATIONS, rows)
    property_type = rng.choice(PROPERTY_TYPES, rows, p=[0.58, 0.16, 0.18, 0.08])
    area = rng.normal(1350, 520, rows).clip(300, 4500).round(0)
    bedrooms = np.clip((area / 520 + rng.normal(0, 0.8, rows)).round(), 1, 6).astype(int)
    bathrooms = np.clip(bedrooms + rng.integers(-1, 2, rows), 1, 7)
    age = rng.integers(0, 35, rows)
    floor = rng.integers(0, 25, rows)
    facing = rng.choice(FACINGS, rows)
    amenities_score = rng.normal(5.8, 2.0, rows).clip(0, 10).round(1)

    location_multiplier = {
        "Mumbai": 16500,
        "Bangalore": 10500,
        "Delhi": 11200,
        "Hyderabad": 8300,
        "Pune": 7900,
        "Chennai": 7600,
    }
    type_bonus = {
        "Apartment": 0,
        "Villa": 3500000,
        "Independent House": 1800000,
        "Studio": -700000,
    }

    base_rate = np.array([location_multiplier[item] for item in location])
    type_adjustment = np.array([type_bonus[item] for item in property_type])
    noise = rng.normal(0, 650000, rows)
    price = (
        area * base_rate
        + bedrooms * 280000
        + bathrooms * 180000
        + amenities_score * 210000
        + floor * 35000
        + type_adjustment
        - age * 115000
        + noise
    ).clip(900000, None)

    return pd.DataFrame(
        {
            "area": area,
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "age": age,
            "location": location,
            "property_type": property_type,
            "floor": floor,
            "facing": facing,
            "amenities_score": amenities_score,
            "price": price.round(2),
        }
    )


def load_house_data(path: str | Path = "data/raw/house_prices.csv") -> pd.DataFrame:
    data_path = Path(path)
    if data_path.exists():
        return pd.read_csv(data_path)

    data_path.parent.mkdir(parents=True, exist_ok=True)
    frame = generate_synthetic_house_data()
    frame.to_csv(data_path, index=False)
    return frame