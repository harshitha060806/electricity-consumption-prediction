
import pandas as pd
import os

file_path = os.path.join("data", "household_power_consumption.txt")

df = pd.read_csv(
    file_path,
    sep=";",
    na_values=["?"],
    low_memory=False
)

# Combine Date and Time
df["Datetime"] = pd.to_datetime(
    df["Date"] + " " + df["Time"],
    format="%d/%m/%Y %H:%M:%S"
)

# Check missing values
missing = df["Global_active_power"].isnull()

print("\nTotal missing records:")
print(missing.sum())

print("\nPercentage of missing records:")
print(round(missing.mean() * 100, 2), "%")

# Identify consecutive missing records
groups = missing.ne(missing.shift()).cumsum()

missing_groups = missing[missing].groupby(groups[missing]).size()

print("\nTotal missing blocks:")
print(len(missing_groups))

print("\nLongest consecutive missing block:")
print(missing_groups.max(), "minutes")

print("\nTop 10 missing blocks:")
print(missing_groups.nlargest(10))
