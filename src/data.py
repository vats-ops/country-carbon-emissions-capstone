
import pandas as pd
import numpy as np

from .config import RAW_DATA_PATH


TARGET = "co2_per_capita"

FEATURES = [
    "country",
    "year",
    "gdp_per_capita",
    "energy_per_capita"
]


def load_raw_data(path=RAW_DATA_PATH):
    """Load the original OWID dataset."""
    return pd.read_csv(path, low_memory=False)


def validate_training_data(df):
    """Clean and validate country-level CO2 data."""

    required_columns = [
        "country",
        "year",
        "co2_per_capita",
        "gdp",
        "population",
        "energy_per_capita"
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    data = df[required_columns].copy()

    # Keep the selected study period
    data = data[
        data["year"].between(2000, 2022)
    ]

    # Convert numeric columns
    numeric_columns = [
        "year",
        "co2_per_capita",
        "gdp",
        "population",
        "energy_per_capita"
    ]

    for col in numeric_columns:
        data[col] = pd.to_numeric(
            data[col],
            errors="coerce"
        )

    # Calculate GDP per person
    data["gdp_per_capita"] = (
        data["gdp"] / data["population"]
    )

    # Replace infinite values
    data = data.replace(
        [np.inf, -np.inf],
        np.nan
    )

    # Remove incomplete observations
    data = data.dropna(
        subset=[
            "country",
            "year",
            "co2_per_capita",
            "gdp_per_capita",
            "energy_per_capita"
        ]
    )

    # Remove invalid values
    data = data[
        (data["gdp_per_capita"] >= 0)
        & (data["energy_per_capita"] >= 0)
        & (data["co2_per_capita"] >= 0)
    ]

    data["year"] = data["year"].astype(int)

    data = data.drop_duplicates(
        subset=["country", "year"]
    )

    return data[
        ["country", "year", "gdp_per_capita",
         "energy_per_capita", "co2_per_capita"]
    ].reset_index(drop=True)


def prepare_data(path=RAW_DATA_PATH):
    """Load and clean the dataset."""
    raw = load_raw_data(path)
    return validate_training_data(raw)
