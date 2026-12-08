import pandas as pd
from fastapi.testclient import TestClient
import api


class FakeModel:
    def predict(self, data):
        return [2.5] * len(data)


def setup_module():
    api.model = FakeModel()
    api.df = pd.DataFrame({
        "country": ["India", "India", "USA"],
        "year": [2021, 2022, 2022],
        "gdp_per_capita": [2000.0, 2500.0, 60000.0],
        "energy_per_capita": [20000.0, 25000.0, 80000.0],
        "co2_per_capita": [1.8, 1.9, 14.0]
    })


client = TestClient(api.app)


def test_home():
    response = client.get("/")
    assert response.status_code == 200


def test_get_countries():
    response = client.get("/countries")
    assert response.status_code == 200
    assert response.json()["total_countries"] == 2


def test_predict_country():
    response = client.post("/predict", json={
        "country": "India",
        "year": 2022,
        "gdp_per_capita": 2500,
        "energy_per_capita": 25000
    })
    assert response.status_code == 200
    assert response.json()["predicted_co2_per_capita"] == 2.5


def test_unknown_country():
    response = client.post("/predict", json={
        "country": "Unknown",
        "year": 2022,
        "gdp_per_capita": 1000,
        "energy_per_capita": 1000
    })
    assert response.status_code == 404


def test_predict_all():
    response = client.post("/predict/all", json={"year": 2022})
    assert response.status_code == 200
    assert response.json()["total_countries"] == 2