import pandas as pd
from src.data import validate_training_data


def test_data_validation():
    sample = pd.DataFrame({
        "country": ["India", "USA"],
        "year": [2021, 2022],
        "co2_per_capita": [1.9, 14.0],
        "gdp": [2000, 60000],
        "population": [100, 1000],
        "energy_per_capita": [20000, 80000]
    })

    result = validate_training_data(sample)

    assert len(result) == 2
    assert result.isnull().sum().sum() == 0
    assert "gdp_per_capita" in result.columns