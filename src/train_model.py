
import pandas as pd
import os
import joblib

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load feature-engineered dataset
df = pd.read_csv(
    "data/modeling_data.csv",
    parse_dates=["Datetime"],
    index_col="Datetime"
)

# Separate features and target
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

X = df[features]
y = df["target"]

# Split data chronologically (80% training, 20% testing)
split_index = int(len(df) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# Create models
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        max_depth=20,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
}

# Create folders
os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

results = []
predictions = pd.DataFrame(index=y_test.index)
predictions["actual"] = y_test

# Baseline: previous hour's consumption
baseline_predictions = X_test["lag_1"]

baseline_mae = mean_absolute_error(y_test, baseline_predictions)
baseline_rmse = mean_squared_error(
    y_test, baseline_predictions
) ** 0.5
baseline_r2 = r2_score(y_test, baseline_predictions)

results.append({
    "Model": "Previous Hour Baseline",
    "MAE": baseline_mae,
    "RMSE": baseline_rmse,
    "R2 Score": baseline_r2
})

predictions["baseline"] = baseline_predictions

# Train and evaluate machine learning models
for name, model in models.items():

    print("\nTraining", name, "...")

    model.fit(X_train, y_train)

    predicted = model.predict(X_test)

    mae = mean_absolute_error(y_test, predicted)
    rmse = mean_squared_error(y_test, predicted) ** 0.5
    r2 = r2_score(y_test, predicted)

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2
    })

    predictions[name] = predicted

    # Save trained model
    filename = name.lower().replace(" ", "_") + ".pkl"
    joblib.dump(model, os.path.join("models", filename))

    print("MAE:", round(mae, 4))
    print("RMSE:", round(rmse, 4))
    print("R2 Score:", round(r2, 4))

# Save evaluation results
results_df = pd.DataFrame(results)
results_df.to_csv("outputs/model_comparison.csv", index=False)

# Save test predictions
predictions.to_csv("outputs/test_predictions.csv")

print("\nModel Comparison:")
print(results_df.to_string(index=False))

print("\nBest model based on MAE:")
print(results_df.loc[results_df["MAE"].idxmin(), "Model"])

print("\nTraining completed!")
print("Trained models saved in the models folder.")
print("Results saved in the outputs folder.")
