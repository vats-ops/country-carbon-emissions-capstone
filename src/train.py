import json
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .data import prepare_data
from .config import ARTIFACTS_DIR, REPORTS_DIR

TARGET = "co2_per_capita"
FEATURES = [
    "country",
    "year",
    "gdp_per_capita",
    "energy_per_capita"
]


def build_pipeline(model):
    preprocessing = ColumnTransformer(
        transformers=[
            (
                "country",
                OneHotEncoder(handle_unknown="ignore"),
                ["country"]
            ),
            (
                "numeric",
                SimpleImputer(strategy="median"),
                ["year", "gdp_per_capita", "energy_per_capita"]
            )
        ]
    )

    return Pipeline([
        ("preprocessing", preprocessing),
        ("model", model)
    ])


def main():
    df = prepare_data()

    # Train on earlier years; test on later years
    train = df[df["year"] <= 2018]
    test = df[df["year"] >= 2019]

    X_train = train[FEATURES]
    y_train = train[TARGET]
    X_test = test[FEATURES]
    y_test = test[TARGET]

    if train.empty or test.empty:
        raise ValueError("Training or testing dataset is empty.")

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            random_state=42,
            n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=3,
            random_state=42
        )
    }

    results = []
    best_mae = float("inf")
    best_model = None
    best_name = None
    best_predictions = None

    for name, estimator in models.items():
        pipeline = build_pipeline(estimator)
        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)

        mae = mean_absolute_error(y_test, predictions)
        rmse = np.sqrt(mean_squared_error(y_test, predictions))
        r2 = r2_score(y_test, predictions)

        results.append({
            "Model": name,
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2
        })

        print(f"\n{name}")
        print(f"MAE:  {mae:.4f}")
        print(f"RMSE: {rmse:.4f}")
        print(f"R2:   {r2:.4f}")

        if mae < best_mae:
            best_mae = mae
            best_model = pipeline
            best_name = name
            best_predictions = predictions

    results_df = pd.DataFrame(results).sort_values("MAE")
    results_df.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)

    joblib.dump(best_model, ARTIFACTS_DIR / "best_model.joblib")

    prediction_results = test[
        ["country", "year", TARGET]
    ].copy()
    prediction_results["predicted_co2_per_capita"] = best_predictions
    prediction_results.to_csv(
        REPORTS_DIR / "test_predictions.csv",
        index=False
    )

    summary = {
        "best_model": best_name,
        "mae": float(best_mae),
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "train_years": "2000-2018",
        "test_years": "2019-2022"
    }

    with open(REPORTS_DIR / "model_summary.json", "w") as file:
        json.dump(summary, file, indent=4)

    print("\n" + "=" * 45)
    print("MODEL COMPARISON")
    print("=" * 45)
    print(results_df.to_string(index=False))

    print("\nBEST MODEL:", best_name)
    print("Saved model: artifacts/best_model.joblib")
    print("Saved reports: reports/")


if __name__ == "__main__":
    main()
