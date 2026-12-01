
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Load cleaned dataset
file_path = "data/cleaned_electricity.csv"

df = pd.read_csv(
    file_path,
    parse_dates=["Datetime"],
    index_col="Datetime"
)

# Create output folder
os.makedirs("outputs", exist_ok=True)

sns.set_theme(style="whitegrid")

# Display basic information
print("\nDataset Information:")
print(df.info())

print("\nDate Range:")
print(df.index.min(), "to", df.index.max())

# 1. Hourly electricity consumption over the first 7 days
first_week = df.iloc[:168]

plt.figure(figsize=(12, 5))
plt.plot(first_week.index, first_week["consumption_kwh"])
plt.title("Hourly Electricity Consumption - First 7 Days")
plt.xlabel("Date")
plt.ylabel("Consumption (kWh)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("outputs/hourly_consumption.png")
plt.close()

# 2. Average electricity consumption by hour
df["hour"] = df.index.hour

hourly_usage = df.groupby("hour")["consumption_kwh"].mean()

plt.figure(figsize=(10, 5))
sns.barplot(x=hourly_usage.index, y=hourly_usage.values)
plt.title("Average Electricity Consumption by Hour")
plt.xlabel("Hour of Day")
plt.ylabel("Average Consumption (kWh)")
plt.tight_layout()
plt.savefig("outputs/hourly_pattern.png")
plt.close()

# 3. Monthly average daily consumption
daily = df["consumption_kwh"].resample("D").agg(["sum", "count"])

# Use only days with all 24 hours available
complete_days = daily[daily["count"] == 24]

monthly_usage = complete_days["sum"].resample("MS").mean()

plt.figure(figsize=(12, 5))
plt.plot(monthly_usage.index, monthly_usage.values, marker="o")
plt.title("Monthly Average Daily Electricity Consumption")
plt.xlabel("Month")
plt.ylabel("Average Daily Consumption (kWh)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("outputs/monthly_consumption.png")
plt.close()

# 4. Average consumption by day of the week and hour
df["day_name"] = df.index.day_name()

days = [
    "Monday", "Tuesday", "Wednesday",
    "Thursday", "Friday", "Saturday", "Sunday"
]

heatmap_data = df.pivot_table(
    values="consumption_kwh",
    index="day_name",
    columns="hour",
    aggfunc="mean"
).reindex(days)

plt.figure(figsize=(14, 6))
sns.heatmap(heatmap_data, cmap="YlOrRd")
plt.title("Electricity Consumption by Day and Hour")
plt.xlabel("Hour of Day")
plt.ylabel("Day of Week")
plt.tight_layout()
plt.savefig("outputs/consumption_heatmap.png")
plt.close()

# 5. Correlation heatmap
numeric_df = df.select_dtypes(include="number")

plt.figure(figsize=(10, 7))
sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Electricity Dataset Correlation Heatmap")
plt.tight_layout()
plt.savefig("outputs/correlation_heatmap.png")
plt.close()

# Print important findings
print("\nAverage Consumption by Hour:")
print(hourly_usage.sort_values(ascending=False).head(5))

print("\nMonthly Average Daily Consumption:")
print(monthly_usage)

print("\nEDA completed successfully!")
print("Graphs saved inside the outputs folder.")
