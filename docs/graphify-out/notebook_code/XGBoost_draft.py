# %% notebook cell 1
# ======================================
# Energy Consumption Prediction (XGBoost)
# ======================================

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error

# --------------------------------------
# Setup
# --------------------------------------
os.makedirs("Result_XGB", exist_ok=True)

# --------------------------------------
# Load Data
# --------------------------------------
df = pd.read_csv("Dataset/PJME_hourly.csv")

df["Datetime"] = pd.to_datetime(df["Datetime"])
df = df.sort_values("Datetime").reset_index(drop=True)

# --------------------------------------
# Feature Engineering
# --------------------------------------
df["year"] = df["Datetime"].dt.year
df["month"] = df["Datetime"].dt.month
df["day"] = df["Datetime"].dt.day
df["hour"] = df["Datetime"].dt.hour
df["weekday"] = df["Datetime"].dt.weekday

# Lag features
df["lag_1"] = df["PJME_MW"].shift(1)
df["lag_24"] = df["PJME_MW"].shift(24)
df["lag_168"] = df["PJME_MW"].shift(168)

# Rolling features (NEW 🔥)
df["rolling_mean_24"] = df["PJME_MW"].rolling(24).mean()
df["rolling_std_24"] = df["PJME_MW"].rolling(24).std()

df = df.dropna().reset_index(drop=True)

TARGET = "PJME_MW"

# --------------------------------------
# Feature Sets
# --------------------------------------
feature_sets = {
    "5_features": ["month", "hour", "weekday", "lag_1", "lag_24"],
    "7_features": ["month", "day", "hour", "weekday", "lag_1", "lag_24", "lag_168"],
    "9_features": ["month", "day", "hour", "weekday", "lag_1", "lag_24", "lag_168",
                   "rolling_mean_24", "rolling_std_24"]
}

# --------------------------------------
# Splits
# --------------------------------------
splits = {
    "80-20": 0.80,
    "90-10": 0.90,
    "95-05": 0.95
}

# --------------------------------------
# RMSE Function
# --------------------------------------
def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))

# --------------------------------------
# Experiments
# --------------------------------------
results = []

for feature_name, features in feature_sets.items():

    X = df[features]
    y = df[TARGET]

    for split_name, split_ratio in splits.items():

        split_index = int(len(df) * split_ratio)

        X_train = X.iloc[:split_index]
        X_test  = X.iloc[split_index:]
        y_train = y.iloc[:split_index]
        y_test  = y.iloc[split_index:]

        # XGBoost Model
        model = XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1
        )

        model.fit(X_train, y_train)

        train_rmse = rmse(y_train, model.predict(X_train))
        test_rmse  = rmse(y_test, model.predict(X_test))
        gap = test_rmse - train_rmse

        results.append({
            "Feature_Set": feature_name,
            "Split": split_name,
            "Train_RMSE": train_rmse,
            "Test_RMSE": test_rmse,
            "RMSE_Gap": gap
        })

        print(f"{feature_name} | {split_name} | "
              f"Train: {train_rmse:.2f} | Test: {test_rmse:.2f} | Gap: {gap:.2f}")

# --------------------------------------
# Results DataFrame
# --------------------------------------
results_df = pd.DataFrame(results)

# Sort by best performance (lowest Test RMSE)
results_df = results_df.sort_values("Test_RMSE")

# Save full results (Excel)
results_df.to_excel("Result_XGB/xgb_results.xlsx", index=False)

# --------------------------------------
# Pivot Table (Comparison)
# --------------------------------------
pivot_table = results_df.pivot(index="Feature_Set", columns="Split", values="Test_RMSE")
pivot_table.to_excel("Result_XGB/xgb_pivot.xlsx")

# --------------------------------------
# Best Model Selection
# --------------------------------------
best_row = results_df.loc[results_df["Test_RMSE"].idxmin()]

print("\n🔥 BEST XGBOOST CONFIG:")
print(best_row)

# --------------------------------------
# Final Model
# --------------------------------------
best_features = feature_sets[best_row["Feature_Set"]]
best_split = splits[best_row["Split"]]

X = df[best_features]
y = df[TARGET]

split_index = int(len(df) * best_split)

X_train = X.iloc[:split_index]
X_test  = X.iloc[split_index:]
y_train = y.iloc[:split_index]
y_test  = y.iloc[split_index:]

model = XGBRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=1
)

model.fit(X_train, y_train)

final_train_rmse = rmse(y_train, model.predict(X_train))
final_test_rmse  = rmse(y_test, model.predict(X_test))

print("\n🎯 FINAL XGBOOST PERFORMANCE:")
print(f"Train RMSE: {final_train_rmse:.2f}")
print(f"Test RMSE: {final_test_rmse:.2f}")

# --------------------------------------
# Plot: RMSE Comparison
# --------------------------------------
avg_rmse = results_df.groupby("Feature_Set")["Test_RMSE"].mean()

plt.figure()
avg_rmse.plot(marker='o')
plt.title("XGBoost Avg Test RMSE")
plt.ylabel("RMSE")
plt.grid()
plt.savefig("Result_XGB/xgb_avg_rmse.png", dpi=300)
plt.show()

print("\n✅ XGBoost pipeline completed!")
