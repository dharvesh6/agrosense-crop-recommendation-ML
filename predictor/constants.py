"""Canonical feature metadata, validation bounds, and agronomic presets."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FeatureSpec:
    """Metadata and validation constraints for one model input feature."""

    name: str
    label: str
    short_label: str
    unit: str
    min_val: float
    max_val: float
    step: float
    placeholder: float
    description: str


FEATURE_SPECS: tuple[FeatureSpec, ...] = (
    FeatureSpec(
        name="N",
        label="Nitrogen (N)",
        short_label="Nitrogen",
        unit="mg/kg",
        min_val=0.0,
        max_val=300.0,
        step=0.1,
        placeholder=90.0,
        description="Soil nitrogen content ratio.",
    ),
    FeatureSpec(
        name="P",
        label="Phosphorus (P)",
        short_label="Phosphorus",
        unit="mg/kg",
        min_val=0.0,
        max_val=300.0,
        step=0.1,
        placeholder=42.0,
        description="Soil phosphorus content ratio.",
    ),
    FeatureSpec(
        name="K",
        label="Potassium (K)",
        short_label="Potassium",
        unit="mg/kg",
        min_val=0.0,
        max_val=400.0,
        step=0.1,
        placeholder=43.0,
        description="Soil potassium content ratio.",
    ),
    FeatureSpec(
        name="temperature",
        label="Temperature",
        short_label="Temp",
        unit="°C",
        min_val=-10.0,
        max_val=60.0,
        step=0.1,
        placeholder=20.9,
        description="Ambient temperature in degrees Celsius.",
    ),
    FeatureSpec(
        name="humidity",
        label="Relative Humidity",
        short_label="Humidity",
        unit="%",
        min_val=0.0,
        max_val=100.0,
        step=0.1,
        placeholder=82.0,
        description="Average relative air humidity percentage.",
    ),
    FeatureSpec(
        name="ph",
        label="Soil pH",
        short_label="pH",
        unit="pH",
        min_val=0.0,
        max_val=14.0,
        step=0.01,
        placeholder=6.5,
        description="Soil acidity or alkalinity level (0–14).",
    ),
    FeatureSpec(
        name="rainfall",
        label="Rainfall",
        short_label="Rainfall",
        unit="mm",
        min_val=0.0,
        max_val=1000.0,
        step=0.1,
        placeholder=202.9,
        description="Seasonal rainfall accumulation in millimeters.",
    ),
)

FEATURE_ORDER: tuple[str, ...] = tuple(spec.name for spec in FEATURE_SPECS)
FEATURE_SPEC_MAP: dict[str, FeatureSpec] = {spec.name: spec for spec in FEATURE_SPECS}

SAMPLE_PROFILES: tuple[dict[str, object], ...] = (
    {
        "id": "rice",
        "name": "Rice Profile",
        "subtitle": "High humidity & monsoon rainfall",
        "values": {
            "N": 90.0,
            "P": 42.0,
            "K": 43.0,
            "temperature": 20.88,
            "humidity": 82.0,
            "ph": 6.50,
            "rainfall": 202.94,
        },
    },
    {
        "id": "chickpea",
        "name": "Chickpea Profile",
        "subtitle": "Dry climate, high phosphorus & potassium",
        "values": {
            "N": 40.0,
            "P": 72.0,
            "K": 77.0,
            "temperature": 17.02,
            "humidity": 16.99,
            "ph": 7.49,
            "rainfall": 88.55,
        },
    },
    {
        "id": "grapes",
        "name": "Grapes Profile",
        "subtitle": "Potassium-rich soil & moderate rain",
        "values": {
            "N": 24.0,
            "P": 130.0,
            "K": 195.0,
            "temperature": 30.0,
            "humidity": 81.54,
            "ph": 6.11,
            "rainfall": 67.13,
        },
    },
    {
        "id": "cotton",
        "name": "Cotton Profile",
        "subtitle": "High nitrogen, warm & moderate moisture",
        "values": {
            "N": 133.0,
            "P": 47.0,
            "K": 24.0,
            "temperature": 24.40,
            "humidity": 79.20,
            "ph": 7.23,
            "rainfall": 90.80,
        },
    },
    {
        "id": "coffee",
        "name": "Coffee Profile",
        "subtitle": "Tropical highland rain & rich nitrogen",
        "values": {
            "N": 91.0,
            "P": 21.0,
            "K": 26.0,
            "temperature": 26.33,
            "humidity": 57.36,
            "ph": 7.26,
            "rainfall": 191.65,
        },
    },
)

CROP_CATEGORIES: dict[str, str] = {
    "rice": "Cereal",
    "maize": "Cereal",
    "chickpea": "Pulse",
    "kidneybeans": "Pulse",
    "pigeonpeas": "Pulse",
    "mothbeans": "Pulse",
    "mungbean": "Pulse",
    "blackgram": "Pulse",
    "lentil": "Pulse",
    "pomegranate": "Fruit",
    "banana": "Fruit",
    "mango": "Fruit",
    "grapes": "Fruit",
    "watermelon": "Fruit",
    "muskmelon": "Fruit",
    "apple": "Fruit",
    "orange": "Fruit",
    "papaya": "Fruit",
    "coconut": "Plantation",
    "cotton": "Fiber Crop",
    "jute": "Fiber Crop",
    "coffee": "Plantation",
}
