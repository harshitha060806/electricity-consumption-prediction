
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

st.set_page_config(
    page_title="Electricity Consumption Prediction",
    page_icon="⚡",
    layout="wide"
)

sns.set_theme(style="whitegrid")

st.title("Electricity Consumption Prediction System")

st.write(
    "Explore historical electricity consumption "
    "and machine learning predictions."
)

# Load data
@st.cache_data
def load_data():
    return pd.read_csv(
        "data/cleaned_electricity.csv",
        parse_dates=["Datetime"],
        index_col="Datetime"
    )

@st.cache_data
def load_predictions():
    return pd.read_csv(
        "outputs/test_predictions.csv",
        parse_dates=["Datetime"],
        index_col="Datetime"
    )

df = load_data()
predictions = load_predictions()

# Sidebar
st.sidebar.header("Dashboard Navigation")

page = st.sidebar.radio(
    "Select a section",
    [
        "Overview",
        "Consumption Analysis",
        "Model Predictions",
        "Model Performance"
    ]
)

# Overview
if page == "Overview":

    st.header("Electricity Consumption Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Recorded Hours",
        f"{len(df):,}"
    )

    col2.metric(
        "Average Hourly Consumption",
        f"{df['consumption_kwh'].mean():.2f} kWh"
    )

    col3.metric(
        "Maximum Hourly Consumption",
        f"{df['consumption_kwh'].max():.2f} kWh"
    )

    st.subheader("Historical Electricity Consumption")

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.plot(
        df.index,
        df["consumption_kwh"],
        linewidth=0.7
    )

    ax.set_xlabel("Date")
    ax.set_ylabel("Consumption (kWh)")
    ax.set_title("Hourly Electricity Consumption")

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Dataset Preview")
    st.dataframe(df.head(10))

# Consumption Analysis
elif page == "Consumption Analysis":

    st.header("Consumption Analysis")

    df_analysis = df.copy()

    df_analysis["hour"] = df_analysis.index.hour
    df_analysis["month"] = df_analysis.index.month

    st.subheader("Average Consumption by Hour")

    hourly_usage = df_analysis.groupby("hour")[
        "consumption_kwh"
    ].mean()

    fig, ax = plt.subplots(figsize=(10, 5))

    sns.barplot(
        x=hourly_usage.index,
        y=hourly_usage.values,
        ax=ax
    )

    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Average Consumption (kWh)")
    ax.set_title("Hourly Consumption Pattern")

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Monthly Average Daily Consumption")

    daily = df_analysis["consumption_kwh"].resample("D").agg(
        total="sum",
        hours="count"
    )

    complete_days = daily[daily["hours"] == 24]

    monthly_usage = complete_days["total"].resample("MS").mean()

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.plot(
        monthly_usage.index,
        monthly_usage.values,
        marker="o"
    )

    ax.set_xlabel("Month")
    ax.set_ylabel("Average Daily Consumption (kWh)")
    ax.set_title("Monthly Average Daily Consumption")

    plt.xticks(rotation=45)
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Consumption Heatmap")

    df_analysis["day_name"] = df_analysis.index.day_name()

    days = [
        "Monday", "Tuesday", "Wednesday",
        "Thursday", "Friday", "Saturday", "Sunday"
    ]

    heatmap_data = df_analysis.pivot_table(
        values="consumption_kwh",
        index="day_name",
        columns="hour",
        aggfunc="mean"
    ).reindex(days)

    fig, ax = plt.subplots(figsize=(14, 6))

    sns.heatmap(
        heatmap_data,
        cmap="YlOrRd",
        ax=ax
    )

    ax.set_title("Consumption by Day and Hour")

    st.pyplot(fig)
    plt.close(fig)

# Model Predictions
elif page == "Model Predictions":

    st.header("Actual vs Predicted Consumption")

    st.write(
        "The following graph compares actual electricity "
        "consumption with Random Forest predictions."
    )

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.plot(
        predictions.index[:168],
        predictions["actual"].iloc[:168],
        label="Actual",
        linewidth=2
    )

    ax.plot(
        predictions.index[:168],
        predictions["Random Forest"].iloc[:168],
        label="Predicted",
        linewidth=2
    )

    ax.set_xlabel("Date")
    ax.set_ylabel("Consumption (kWh)")
    ax.legend()

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Prediction Records")

    st.dataframe(
        predictions.head(100)
    )

# Model Performance
elif page == "Model Performance":

    st.header("Model Performance Comparison")

    results = pd.read_csv(
        "outputs/model_comparison.csv"
    )

    st.subheader("Evaluation Metrics")

    st.dataframe(
        results.style.format({
            "MAE": "{:.4f}",
            "RMSE": "{:.4f}",
            "R2 Score": "{:.4f}"
        }),
        use_container_width=True
    )

    st.subheader("MAE Comparison")

    fig, ax = plt.subplots(figsize=(9, 5))

    sns.barplot(
        data=results,
        x="Model",
        y="MAE",
        ax=ax
    )

    ax.set_ylabel("Mean Absolute Error (kWh)")
    ax.set_title("Model Comparison")

    plt.xticks(rotation=15)
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Random Forest Feature Importance")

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
    }).sort_values(
        by="Importance",
        ascending=False
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    sns.barplot(
        data=importance_df,
        x="Importance",
        y="Feature",
        ax=ax
    )

    ax.set_title("Feature Importance")

    st.pyplot(fig)
    plt.close(fig)

st.sidebar.markdown("---")
st.sidebar.caption("Built with Python, Pandas, Scikit-learn and Streamlit")
