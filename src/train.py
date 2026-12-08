
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.dummy import DummyRegressor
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


def calculate_metrics(y_test, predictions):
    return {
        "MAE": mean_absolute_error(y_test, predictions),
        "RMSE": np.sqrt(mean_squared_error(y_test, predictions)),
        "R2": r2_score(y_test, predictions)
    }


def create_comparison_plot(results_df):
    metrics = ["MAE", "RMSE", "R2"]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    for ax, metric in zip(axes, metrics):
        ax.bar(
            results_df["Model"],
            results_df[metric]
        )
        ax.set_title(f"Model Comparison - {metric}")
        ax.set_ylabel(metric)
        ax.tick_params(axis="x", rotation=35)
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    plot_path = REPORTS_DIR / "model_vs_baseline.png"
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved comparison chart: {plot_path}")


def main():
    df = prepare_data()

    # Train on earlier years; test on later years
    train = df[df["year"] <= 2018]
    test = df[df["year"] >= 2019]

    if train.empty or test.empty:
        raise ValueError("Training or testing dataset is empty.")

    X_train = train[FEATURES]
    y_train = train[TARGET]
    X_test = test[FEATURES]
    y_test = test[TARGET]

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

    # Train and evaluate the actual ML models
    for name, estimator in models.items():
        pipeline = build_pipeline(estimator)
        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)
        metrics = calculate_metrics(y_test, predictions)

        results.append({
            "Model": name,
            **metrics
        })

        print(f"\n{name}")
        for metric, value in metrics.items():
            print(f"{metric}: {value:.4f}")

        # Select the best actual ML model using MAE
        if metrics["MAE"] < best_mae:
            best_mae = metrics["MAE"]
            best_model = pipeline
            best_name = name
            best_predictions = predictions

    # Train baseline model
    baseline = build_pipeline(
        DummyRegressor(strategy="mean")
    )
    baseline.fit(X_train, y_train)

    baseline_predictions = baseline.predict(X_test)
    baseline_metrics = calculate_metrics(
        y_test,
        baseline_predictions
    )

    results.append({
        "Model": "Dummy Regressor (Baseline)",
        **baseline_metrics
    })

    print("\nDummy Regressor (Baseline)")
    for metric, value in baseline_metrics.items():
        print(f"{metric}: {value:.4f}")

    # Save model comparison report
    results_df = pd.DataFrame(results).sort_values("MAE")
    results_df.to_csv(
        REPORTS_DIR / "model_comparison.csv",
        index=False
    )

    # Save best actual ML model
    joblib.dump(
        best_model,
        ARTIFACTS_DIR / "best_model.joblib"
    )

    # Save test predictions
    prediction_results = test[
        ["country", "year", TARGET]
    ].copy()

    prediction_results["predicted_co2_per_capita"] = best_predictions

    prediction_results.to_csv(
        REPORTS_DIR / "test_predictions.csv",
        index=False
    )

    # Save model summary
    summary = {
        "best_model": best_name,
        "mae": float(best_mae),
        "baseline_mae": float(baseline_metrics["MAE"]),
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "train_years": "2000-2018",
        "test_years": "2019-2022"
    }

    with open(
        REPORTS_DIR / "model_summary.json",
        "w"
    ) as file:
        json.dump(summary, file, indent=4)

    # Generate visual comparison
    create_comparison_plot(results_df)

    print("\n" + "=" * 45)
    print("MODEL COMPARISON")
    print("=" * 45)
    print(results_df.to_string(index=False))

    print("\nBEST MODEL:", best_name)
    print("Saved model: artifacts/best_model.joblib")
    print("Saved reports: reports/")


if __name__ == "__main__":
    main()
