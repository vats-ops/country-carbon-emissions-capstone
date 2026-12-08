from .data import prepare_data

df = prepare_data()

print("\nDATASET SUMMARY")
print("-" * 40)
print("Rows:", len(df))
print("Countries:", df["country"].nunique())
print("Years:", df["year"].min(), "-", df["year"].max())

print("\nTOP 10 COUNTRIES BY AVERAGE CO2 PER CAPITA")
print("-" * 40)
print(
    df.groupby("country")["co2_per_capita"]
    .mean()
    .sort_values(ascending=False)
    .head(10)
    .round(3)
    .to_string()
)
