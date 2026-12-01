
import pandas as pd

df = pd.read_csv(
    "data/cleaned_electricity.csv",
    parse_dates=["Datetime"],
    index_col="Datetime"
)

# Count complete days in each month
daily = df["consumption_kwh"].resample("D").agg(
    total_consumption="sum",
    recorded_hours="count"
)

daily["complete_day"] = daily["recorded_hours"] == 24

monthly = daily.resample("MS").agg(
    complete_days=("complete_day", "sum"),
    average_daily_consumption=("total_consumption", "mean")
)

print("\nMonthly Data Coverage:")
print(monthly.loc["2008-07":"2008-09"])

print("\nAugust 2008 daily records:")
print(daily.loc["2008-08-01":"2008-08-31"])
