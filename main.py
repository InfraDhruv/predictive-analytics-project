#!/usr/bin/env python3
"""
Predictive analytics pipeline:
- Generates synthetic sales data (3 years)
- Trains a Linear Regression model
- Forecasts the next 12 months
- Saves visualizations and a short report
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import timedelta

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Paths
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "sales_data.csv")
IMG_DIR = os.path.join(BASE_DIR, "images")
REPORT_DIR = os.path.join(BASE_DIR, "reports")
REPORT_PATH = os.path.join(REPORT_DIR, "report.md")

os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
os.makedirs(IMG_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)


# 1. Generate synthetic data

def generate_data(path: str) -> pd.DataFrame:
    end = pd.to_datetime("2022-12-31")
    start = end - pd.DateOffset(years=3)
    dates = pd.date_range(start, end, freq="D")
    base = 1000 + 2 * np.arange(len(dates))
    season = 15 * np.sin(2 * np.pi * dates.dayofyear / 365)
    rng = np.random.default_rng(42)
    noise = rng.normal(0, 40, len(dates))
    sales = base + season + noise
    df = pd.DataFrame({"date": dates, "sales": sales})
    df.to_csv(path, index=False)
    return df


# 2. Load data

def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    df.dropna(inplace=True)
    df["sales"] = df["sales"].astype(float)
    return df


# 3. Visualizations

def plot_time_series(df: pd.DataFrame):
    plt.figure(figsize=(12, 5))
    sns.lineplot(data=df, x="date", y="sales", marker="o")
    plt.title("Historical Sales")
    plt.xlabel("Date")
    plt.ylabel("Sales")
    plt.tight_layout()
    out = os.path.join(IMG_DIR, "date_plot.png")
    plt.savefig(out)
    plt.close()
    return out

def plot_histogram(df: pd.DataFrame):
    plt.figure(figsize=(8, 5))
    sns.histplot(df["sales"], kde=True, bins=30, color="#4c72b0")
    plt.title("Sales Distribution")
    plt.xlabel("Sales")
    plt.tight_layout()
    out = os.path.join(IMG_DIR, "histogram.png")
    plt.savefig(out)
    plt.close()
    return out

def plot_forecast(df: pd.DataFrame, dates: pd.DatetimeIndex, preds: np.ndarray):
    plt.figure(figsize=(12, 5))
    plt.plot(df["date"], df["sales"], label="Historical", color="#1f77b4")
    plt.plot(dates, preds, label="Forecast", color="#ff7f0e")
    plt.title("12‑Month Sales Forecast")
    plt.xlabel("Date")
    plt.ylabel("Sales")
    plt.legend()
    plt.tight_layout()
    out = os.path.join(IMG_DIR, "forecast.png")
    plt.savefig(out)
    plt.close()
    return out

# 4. Model training
def train_model(df: pd.DataFrame):
    X = df.index.values.reshape(-1, 1)
    y = df["sales"].values
    model = LinearRegression()
    model.fit(X, y)
    preds = model.predict(X)
    mae = mean_absolute_error(y, preds)
    mse = mean_squared_error(y, preds)
    r2 = r2_score(y, preds)
    return model, mae, mse, r2, preds

# 5. Future forecast
def future_forecast(model: LinearRegression, start_idx: int, periods: int = 365):
    X_future = np.arange(start_idx + 1, start_idx + 1 + periods).reshape(-1, 1)
    return model.predict(X_future)

# 6. Report
def write_report(path: str, mae: float, mse: float, r2: float, dates: pd.DatetimeIndex, preds: np.ndarray):
    with open(path, "w") as f:
        f.write("# Sales Forecast Report\n\n")
        f.write(f"- MAE: {mae:.2f}\n")
        f.write(f"- MSE: {mse:.2f}\n")
        f.write(f"- R²: {r2:.3f}\n\n")
        f.write("## Forecast\n")
        f.write(f"- Horizon: {len(preds)} days (~12 months)\n")
        f.write("- Plot saved as `images/forecast.png`\n")
    print(f"Report written to {path}")

# 7. Main
def main():
    # generate data if missing
    if not os.path.exists(DATA_PATH):
        _ = generate_data(DATA_PATH)

    df = load_data(DATA_PATH)

    # visualizations
    plot_time_series(df)
    plot_histogram(df)

    # train model
    model, mae, mse, r2, train_preds = train_model(df)

    # future forecast
    future_preds = future_forecast(model, df.index.max(), periods=365)
    future_dates = pd.date_range(
        start=df["date"].max() + timedelta(days=1),
        periods=len(future_preds),
        freq="D"
    )

    # plot forecast
    plot_forecast(df, future_dates, future_preds)

    # write report
    write_report(REPORT_PATH, mae, mse, r2, future_dates, future_preds)

    print("Pipeline completed.")

if __name__ == "__main__":
    main()