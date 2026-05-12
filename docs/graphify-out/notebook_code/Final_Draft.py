# %% notebook cell 1
# ======================================
# ENERGY CONSUMPTION ANALYSIS AND FORECASTING
# FINAL CLEAN PIPELINE
# ======================================

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error

# --------------------------------------
# Setup
# --------------------------------------
os.makedirs("Final_Result", exist_ok=True)

# --------------------------------------
# Load Data
# --------------------------------------
df = pd.read_csv("Dataset/PJME_hourly.csv")

df["Datetime"] = pd.to_datetime(df["Datetime"])
df = df.sort_values("Datetime").reset_index(drop=True)

# --------------------------------------
# Feature Engineering
# --------------------------------------
df["month"] = df["Datetime"].dt.month
df["day"] = df["Datetime"].dt.day
df["hour"] = df["Datetime"].dt.hour
df["weekday"] = df["Datetime"].dt.weekday

df["lag_1"] = df["PJME_MW"].shift(1)
df["lag_24"] = df["PJME_MW"].shift(24)
df["lag_168"] = df["PJME_MW"].shift(168)

df["rolling_mean_24"] = df["PJME_MW"].rolling(24).mean()
df["rolling_std_24"] = df["PJME_MW"].rolling(24).std()

df = df.dropna().reset_index(drop=True)

TARGET = "PJME_MW"

# --------------------------------------
# Metrics
# --------------------------------------
def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))

def mape(y_true, y_pred):
    y_true = np.where(y_true == 0, 1e-8, y_true)
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100

# --------------------------------------
# Features (same for all models)
# --------------------------------------
features = [
    "month", "day", "hour", "weekday",
    "lag_1", "lag_24", "lag_168",
    "rolling_mean_24", "rolling_std_24"
]

# --------------------------------------
# Splits (same for all models)
# --------------------------------------
splits = {
    "70-30": 0.70,
    "80-20": 0.80,
    "90-10": 0.90,
    "95-05": 0.95
}

# --------------------------------------
# Run All Models
# --------------------------------------
results = []

for split_name, ratio in splits.items():

    idx = int(len(df) * ratio)

    X = df[features]
    y = df[TARGET]

    X_train, X_test = X.iloc[:idx], X.iloc[idx:]
    y_train, y_test = y.iloc[:idx], y.iloc[idx:]

    # =====================
    # Linear Regression
    # =====================
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    lr_pred = lr.predict(X_test)

    results.append({
        "Model": "Linear Regression",
        "Split": split_name,
        "RMSE": rmse(y_test, lr_pred),
        "MAPE (%)": mape(y_test, lr_pred)
    })

    # =====================
    # Random Forest
    # =====================
    rf = RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=1
    )
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)

    results.append({
        "Model": "Random Forest",
        "Split": split_name,
        "RMSE": rmse(y_test, rf_pred),
        "MAPE (%)": mape(y_test, rf_pred)
    })

    # =====================
    # XGBoost
    # =====================
    xgb = XGBRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=1
    )
    xgb.fit(X_train, y_train)
    xgb_pred = xgb.predict(X_test)

    results.append({
        "Model": "XGBoost",
        "Split": split_name,
        "RMSE": rmse(y_test, xgb_pred),
        "MAPE (%)": mape(y_test, xgb_pred)
    })

# --------------------------------------
# Results DataFrame
# --------------------------------------
final_df = pd.DataFrame(results)
final_df["Accuracy (%)"] = 100 - final_df["MAPE (%)"]

# Sort
final_df = final_df.sort_values(["Model", "RMSE"])

# Save results
final_df.to_csv("Final_Result/final_comparison.csv", index=False)
final_df.to_excel("Final_Result/final_comparison.xlsx", index=False)

# Pivot Table
pivot_rmse = final_df.pivot(index="Model", columns="Split", values="RMSE")
pivot_rmse.to_excel("Final_Result/pivot_rmse.xlsx")

pivot_mape = final_df.pivot(index="Model", columns="Split", values="MAPE (%)")
pivot_mape.to_excel("Final_Result/pivot_mape.xlsx")

# --------------------------------------
# Graph 1: RMSE Comparison
# --------------------------------------
plt.figure()

for model in final_df["Model"].unique():
    subset = final_df[final_df["Model"] == model]
    plt.plot(subset["Split"], subset["RMSE"], marker='o', label=model)

plt.title("RMSE Comparison Across Models")
plt.xlabel("Train-Test Split")
plt.ylabel("RMSE (MW)")
plt.legend()
plt.grid()

plt.savefig("Final_Result/rmse_comparison.png", dpi=300)
plt.show()

# --------------------------------------
# Graph 2: MAPE Comparison
# --------------------------------------
plt.figure()

for model in final_df["Model"].unique():
    subset = final_df[final_df["Model"] == model]
    plt.plot(subset["Split"], subset["MAPE (%)"], marker='o', label=model)

plt.title("MAPE Comparison Across Models")
plt.xlabel("Train-Test Split")
plt.ylabel("MAPE (%)")
plt.legend()
plt.grid()

plt.savefig("Final_Result/mape_comparison.png", dpi=300)
plt.show()

# --------------------------------------
# Graph 3: Average RMSE Bar Chart
# --------------------------------------
plt.figure()

avg_rmse = final_df.groupby("Model")["RMSE"].mean()
avg_rmse.plot(kind="bar")

plt.title("Average RMSE by Model")
plt.ylabel("RMSE (MW)")
plt.grid(axis='y')

plt.savefig("Final_Result/avg_rmse_bar.png", dpi=300)
plt.show()

# --------------------------------------
# Done
# --------------------------------------
print("\nFINAL RESULTS:")
print(final_df)

print("\nProject Completed Successfully")

# %% notebook cell 2
# ======================================
# Actual vs Predicted (XGBoost)
# ======================================

# Use BEST split (90-10 usually)
best_split = 0.90
idx = int(len(df) * best_split)

X = df[features]
y = df[TARGET]

X_train = X.iloc[:idx]
X_test  = X.iloc[idx:]
y_train = y.iloc[:idx]
y_test  = y.iloc[idx:]

# Train best model again
xgb = XGBRegressor(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=1
)

xgb.fit(X_train, y_train)

y_pred = xgb.predict(X_test)

prediction_df = pd.DataFrame({
    "Datetime": df.loc[idx:, "Datetime"].reset_index(drop=True),
    "Actual": y_test.reset_index(drop=True),
    "Predicted": pd.Series(y_pred),
    "Error": y_test.reset_index(drop=True) - pd.Series(y_pred)
})
prediction_df.to_csv("Final_Result/xgb_predictions_90_10.csv", index=False)

# --------------------------------------
# Plot
# --------------------------------------
plt.figure(figsize=(12,5))

plt.plot(y_test.values[:200], label="Actual")
plt.plot(y_pred[:200], label="Predicted")

plt.title("Actual vs Predicted Energy Consumption (XGBoost)")
plt.xlabel("Time")
plt.ylabel("Energy (MW)")
plt.legend()
plt.grid()

plt.savefig("Final_Result/actual_vs_predicted.png", dpi=300)
plt.show()

# %% notebook cell 3
# ======================================
# Residual Plot
# ======================================

residuals = y_test.values - y_pred

plt.figure(figsize=(10,5))
plt.scatter(y_pred, residuals, alpha=0.5)

plt.axhline(0, linestyle='--')  # zero error line

plt.title("Residual Plot (XGBoost)")
plt.xlabel("Predicted Values")
plt.ylabel("Residuals (Actual - Predicted)")
plt.grid()

plt.savefig("Final_Result/residual_plot.png", dpi=300)
plt.show()

# %% notebook cell 4
# ======================================
# Residual Distribution
# ======================================

plt.figure(figsize=(8,5))
plt.hist(residuals, bins=50)

plt.title("Residual Distribution")
plt.xlabel("Residual Value")
plt.ylabel("Frequency")
plt.grid()

plt.savefig("Final_Result/residual_histogram.png", dpi=300)
plt.show()
