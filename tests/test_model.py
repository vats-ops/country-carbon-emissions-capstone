import joblib
import shutil
import pandas as pd
import numpy as np
from pathlib import Path

MODEL_PATH = (
    Path(__file__).resolve().parents[1]
    / "artifacts"
    / "best_model.joblib"
)


def test_model_prediction(tmp_path):
    assert MODEL_PATH.exists()

    temporary_model = tmp_path / "test_model.joblib"
    shutil.copy2(MODEL_PATH, temporary_model)

    model = joblib.load(temporary_model)

    sample = pd.DataFrame([{
        "country": "India",
        "year": 2022,
        "gdp_per_capita": 2500.0,
        "energy_per_capita": 25000.0
    }])

    prediction = model.predict(sample)

    assert len(prediction) == 1
    assert np.isfinite(prediction[0])