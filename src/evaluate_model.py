
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Load test predictions
df = pd.read_csv(
    "outputs/test_predictions.csv",
    parse_dates=["Datetime"],
    index_col="Datetime"
)

os.makedirs("outputs", exist_ok=True)
sns.set_theme(style="whitegrid")

# 1. Actual vs Predicted Consumption
plt.figure(figsize=(14, 6))

plt.plot(
    df.index[:168],
    df["actual"].iloc[:168],
    label="Actual",
    linewidth=2
)

plt.plot(
    df.index[:168],
    df["Random Forest"].iloc[:168],
    label="Random Forest Prediction",
    linewidth=2
)

plt.title("Actual vs Predicted Electricity Consumption")
plt.xlabel("Date")
plt.ylabel("Consumption (kWh)")
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig("outputs/actual_vs_predicted.png")
plt.close()

# 2. Prediction Error Distribution
df["error"] = df["actual"] - df["Random Forest"]

plt.figure(figsize=(10, 5))

sns.histplot(
    df["error"],
    bins=40,
    kde=True
)

plt.title("Distribution of Random Forest Prediction Errors")
plt.xlabel("Prediction Error (kWh)")
plt.ylabel("Frequency")
plt.tight_layout()

plt.savefig("outputs/prediction_errors.png")
plt.close()

# 3. Random Forest Feature Importance
importances = pd.read_csv(
    "outputs/model_comparison.csv"
)

import joblib

model = joblib.load("models/random_forest.pkl")

feature_names = [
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

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": model.feature_importances_
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

plt.figure(figsize=(10, 6))

sns.barplot(
    data=importance_df,
    x="Importance",
    y="Feature"
)

plt.title("Random Forest Feature Importance")
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.tight_layout()

plt.savefig("outputs/feature_importance.png")
plt.close()

print("\nFeature Importance:")
print(importance_df.to_string(index=False))

print("\nModel evaluation graphs created successfully!")
print("Check the outputs folder.")
