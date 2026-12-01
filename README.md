# Electricity Consumption Prediction System

An end-to-end Python machine learning project that analyses household electricity consumption and predicts hourly energy usage using historical consumption patterns.

## Project Overview

This project uses historical electricity consumption data to explore usage patterns, identify peak consumption hours, and build machine learning models to predict hourly electricity consumption.

A Streamlit dashboard provides an interactive interface to explore the data and model results.

## Features

- Data cleaning and preprocessing
- Missing-value analysis
- Exploratory data analysis (EDA)
- Hourly, daily, and monthly consumption analysis
- Time-based feature engineering
- Electricity consumption prediction
- Comparison of machine learning models
- Interactive Streamlit dashboard

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib

## Machine Learning Models

The project compares three approaches:

1. Previous-hour baseline
2. Linear Regression
3. Random Forest Regression

### Model Performance

| Model | MAE | RMSE | R² Score |
|---|---:|---:|---:|
| Previous-hour baseline | 0.3958 | 0.6014 | 0.3473 |
| Linear Regression | 0.3686 | 0.5180 | 0.5157 |
| Random Forest | 0.3403 | 0.4905 | 0.5657 |

Random Forest achieved the best performance among the evaluated models.

## Dataset

This project uses the **Individual Household Electric Power Consumption** dataset from the UCI Machine Learning Repository.

Dataset link: https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption

The dataset contains measurements collected from a household in France between December 2006 and November 2010.

The original dataset is not included in this repository because of its large file size.

Download the dataset and place `household_power_consumption.txt` inside the `data/` directory before running the preprocessing pipeline.

## Project Structure

```text
electricity-consumption-prediction/
│
├── app.py
├── data/
├── models/
├── outputs/
├── src/
│   ├── load_data.py
│   ├── check_missing.py
│   ├── check_coverage.py
│   ├── preprocess_data.py
│   ├── eda.py
│   ├── feature_engineering.py
│   ├── train_model.py
│   └── evaluate_model.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

Clone the repository:

```bash
git clone https://github.com/YOUR-USERNAME/electricity-consumption-prediction.git
cd electricity-consumption-prediction
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the Project

After downloading the original dataset into the `data/` directory, run the scripts from the project root in this order:

```bash
python src/load_data.py
python src/check_missing.py
python src/preprocess_data.py
python src/check_coverage.py
python src/eda.py
python src/feature_engineering.py
python src/train_model.py
python src/evaluate_model.py
```

Launch the Streamlit dashboard:

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal, usually:

```text
http://localhost:8501
```

## Dashboard

The dashboard includes:

- Overview
- Consumption Analysis
- Model Predictions
- Model Performance

## Important Note

The model is trained and evaluated using historical data from a single household. Its results should not be interpreted as guaranteed predictions for other households or future conditions. The dashboard displays historical test-set predictions rather than a live forecast for a new household.

## Future Improvements

- Experiment with additional machine learning models
- Improve prediction accuracy
- Add more detailed consumption visualizations
- Deploy the dashboard online
