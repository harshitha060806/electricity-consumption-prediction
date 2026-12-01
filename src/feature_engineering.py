
import pandas as pd
import os

# Load cleaned dataset
df = pd.read_csv(
    "data/cleaned_electricity.csv",
    parse_dates=["Datetime"],
    index_col="Datetime"
)

# Sort by datetime
df = df.sort_index()

# Create a continuous hourly timeline
df = df.asfreq("h")

# Target column
df["target"] = df["consumption_kwh"]

# Calendar features
df["hour"] = df.index.hour
df["day"] = df.index.day
df["month"] = df.index.month
df["day_of_week"] = df.index.dayofweek

# Weekend indicator
df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

# Previous consumption features
df["lag_1"] = df["target"].shift(1)
df["lag_24"] = df["target"].shift(24)
df["lag_168"] = df["target"].shift(168)

# Rolling average of previous 24 hours
df["rolling_mean_24"] = (
    df["target"].shift(1).rolling(window=24).mean()
)

# Select features and target
features = [
    "hour",
    "day",
    "month",
    "day_of_week",
    "is_weekend",
    "lag_1",
    "lag_24",
    "lag_168",
    "rolling_mean_24"
]

target = "target"

# Remove rows with missing feature or target values
model_df = df[features + [target]].dropna()

# Save feature-engineered dataset
os.makedirs("data", exist_ok=True)

model_df.to_csv("data/modeling_data.csv")

print("\nFeature Engineering Completed!")

print("\nOriginal dataset shape:")
print(df.shape)

print("\nFinal modeling dataset shape:")
print(model_df.shape)

print("\nFeatures created:")
print(features)

print("\nFirst 5 rows:")
print(model_df.head())

print("\nMissing values:")
print(model_df.isnull().sum())

print("\nTarget statistics:")
print(model_df[target].describe())

print("\nSaved to data/modeling_data.csv")
