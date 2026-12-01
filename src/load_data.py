
import pandas as pd
import os

file_path = os.path.join("data", "household_power_consumption.txt")

df = pd.read_csv(
    file_path,
    sep=";",
    low_memory=False,
    na_values=["?"]
)

print("\nFirst 5 rows:")
print(df.head())

print("\nDataset shape:")
print(df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nDataset information:")
print(df.info())

print("\nMissing values:")
print(df.isnull().sum())
