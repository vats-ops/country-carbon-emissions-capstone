import streamlit as st
import pandas as pd
import joblib
import json
from pathlib import Path

from src.data import prepare_data

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "artifacts" / "best_model.joblib"
SUMMARY_PATH = BASE_DIR / "reports" / "model_summary.json"

st.set_page_config(
    page_title="Carbon Emissions Intelligence",
    page_icon="??",
    layout="wide"
)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_data():
    return prepare_data()

model = load_model()
df = load_data()

with open(SUMMARY_PATH, "r") as f:
    summary = json.load(f)

st.title("?? Country Carbon Emissions Intelligence")
st.markdown(
    "An interactive machine learning platform for exploring "
    "and predicting CO2 emissions per capita."
)

st.divider()

# Model performance
st.subheader("Model Performance")

c1, c2, c3 = st.columns(3)
c1.metric("Best Model", summary["best_model"])
c2.metric("Test MAE", f'{summary["mae"]:.4f}')
c3.metric("Training Observations", f'{summary["train_rows"]:,}')

st.divider()

# Prediction section
st.subheader("?? Predict CO2 Emissions Per Capita")
st.write("Enter the country and economic/energy indicators below.")

countries = sorted(df["country"].unique())

col1, col2 = st.columns(2)

with col1:
    country = st.selectbox("Select Country", countries)

    year = st.slider(
        "Select Year",
        min_value=2000,
        max_value=2035,
        value=2025
    )

with col2:
    country_data = df[df["country"] == country]

    default_gdp = float(country_data["gdp_per_capita"].median())
    default_energy = float(country_data["energy_per_capita"].median())

    gdp = st.number_input(
        "GDP Per Capita",
        min_value=0.0,
        value=default_gdp,
        step=100.0
    )

    energy = st.number_input(
        "Energy Consumption Per Capita",
        min_value=0.0,
        value=default_energy,
        step=100.0
    )

if st.button("Predict CO2 Emissions", type="primary"):
    input_data = pd.DataFrame([{
        "country": country,
        "year": year,
        "gdp_per_capita": gdp,
        "energy_per_capita": energy
    }])

    prediction = model.predict(input_data)[0]

    st.success("Prediction completed!")

    st.metric(
        "Predicted CO2 Per Capita",
        f"{prediction:.3f} tonnes"
    )

    st.caption(
        "This is a model estimate based on the supplied inputs, "
        "not an official forecast."
    )

st.divider()

# Historical analysis
st.subheader("?? Historical CO2 Emissions")

selected_country = st.selectbox(
    "Explore historical emissions",
    countries,
    key="history_country"
)

history = df[df["country"] == selected_country].sort_values("year")

st.line_chart(
    history.set_index("year")["co2_per_capita"],
    y_label="CO2 per capita (tonnes)"
)

st.divider()

# Dataset overview
st.subheader("?? Dataset Overview")

m1, m2, m3 = st.columns(3)
m1.metric("Countries", df["country"].nunique())
m2.metric("Observations", f"{len(df):,}")
m3.metric("Study Period", f'{df["year"].min()}–{df["year"].max()}')

st.dataframe(df.head(20), use_container_width=True)

st.caption("Built with Python, Scikit-learn and Streamlit.")

