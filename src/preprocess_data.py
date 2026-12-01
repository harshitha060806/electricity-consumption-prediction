
import pandas as pd
import os

# Load dataset
file_path = os.path.join("data", "household_power_consumption.txt")

df = pd.read_csv(
    file_path,
    sep=";",
    na_values=["?"],
    low_memory=False
)

print("Original dataset shape:", df.shape)

# Convert Date and Time into datetime
df["Datetime"] = pd.to_datetime(
    df["Date"] + " " + df["Time"],
    format="%d/%m/%Y %H:%M:%S"
)

# Sort records by datetime
df = df.sort_values("Datetime")

# Remove records with missing electricity measurements
df = df.dropna(subset=["Global_active_power"])

print("Shape after removing missing values:", df.shape)

# Set datetime as index
df = df.set_index("Datetime")

# Convert minute-level data into hourly data
hourly = df.resample("h").agg(
    active_power_sum=("Global_active_power", "sum"),
    valid_minutes=("Global_active_power", "count"),
    avg_voltage=("Voltage", "mean"),
    avg_reactive_power=("Global_reactive_power", "mean"),
    avg_intensity=("Global_intensity", "mean"),
    sub_metering_1=("Sub_metering_1", "sum"),
    sub_metering_2=("Sub_metering_2", "sum"),
    sub_metering_3=("Sub_metering_3", "sum")
)

# Keep only complete hours
hourly = hourly[hourly["valid_minutes"] == 60].copy()

# Calculate hourly electricity consumption in kWh
hourly["consumption_kwh"] = hourly["active_power_sum"] / 60

# Convert sub-metering readings from Wh to kWh
hourly["sub_metering_1"] = hourly["sub_metering_1"] / 1000
hourly["sub_metering_2"] = hourly["sub_metering_2"] / 1000
hourly["sub_metering_3"] = hourly["sub_metering_3"] / 1000

# Remove temporary columns
hourly = hourly.drop(
    columns=["active_power_sum", "valid_minutes"]
)

# Save cleaned dataset
output_path = os.path.join("data", "cleaned_electricity.csv")

hourly.to_csv(output_path)

print("\nData preprocessing completed!")

print("\nCleaned dataset shape:")
print(hourly.shape)

print("\nFirst 5 rows:")
print(hourly.head())

print("\nMissing values:")
print(hourly.isnull().sum())

print("\nHourly consumption statistics:")
print(hourly["consumption_kwh"].describe())

print("\nCleaned dataset saved to:", output_path)
