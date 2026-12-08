
from pathlib import Path
import matplotlib.pyplot as plt

from .data import prepare_data


BASE_DIR = Path(__file__).resolve().parents[1]
REPORTS_DIR = BASE_DIR / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def run_eda():
    df = prepare_data()

    print("\nDATASET SUMMARY")
    print("-" * 40)
    print("Rows:", len(df))
    print("Countries:", df["country"].nunique())
    print("Years:", df["year"].min(), "-", df["year"].max())

    # 1. Top 10 countries by average CO2 per capita
    top_countries = (
        df.groupby("country")["co2_per_capita"]
        .mean()
        .sort_values(ascending=False)
        .head(10)
        .sort_values()
    )

    plt.figure(figsize=(11, 6))
    top_countries.plot(kind="barh")
    plt.title("Top 10 Countries by Average CO2 Per Capita")
    plt.xlabel("CO2 per capita (tonnes per person)")
    plt.ylabel("Country")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "top_10_countries.png", dpi=300)
    plt.close()

    # 2. CO2 emissions distribution
    plt.figure(figsize=(10, 6))
    df["co2_per_capita"].dropna().plot(
        kind="hist", bins=40, edgecolor="black"
    )
    plt.title("Distribution of CO2 Emissions Per Capita")
    plt.xlabel("CO2 per capita (tonnes per person)")
    plt.ylabel("Number of observations")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "co2_distribution.png", dpi=300)
    plt.close()

    # 3. Average CO2 emissions over time
    yearly_trend = df.groupby("year")["co2_per_capita"].mean()

    plt.figure(figsize=(11, 6))
    yearly_trend.plot(kind="line", marker="o")
    plt.title("Average CO2 Emissions Per Capita Over Time")
    plt.xlabel("Year")
    plt.ylabel("Average CO2 per capita")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "yearly_emissions_trend.png", dpi=300)
    plt.close()

    # 4. GDP vs CO2 emissions
    plt.figure(figsize=(10, 6))
    plt.scatter(
        df["gdp_per_capita"],
        df["co2_per_capita"],
        alpha=0.35
    )
    plt.title("GDP Per Capita vs CO2 Emissions Per Capita")
    plt.xlabel("GDP per capita")
    plt.ylabel("CO2 per capita")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "gdp_vs_co2.png", dpi=300)
    plt.close()

    print("\nEDA VISUALIZATIONS SAVED")
    print("-" * 40)
    print("1. top_10_countries.png")
    print("2. co2_distribution.png")
    print("3. yearly_emissions_trend.png")
    print("4. gdp_vs_co2.png")


if __name__ == "__main__":
    run_eda()
