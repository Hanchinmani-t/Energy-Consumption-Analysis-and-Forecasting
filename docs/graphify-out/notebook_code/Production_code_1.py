# %% notebook cell 1
# ======================================
# Energy Consumption RF Experiments
# ======================================

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

# --------------------------------------
# Setup: output folder
# --------------------------------------
os.makedirs("Result", exist_ok=True)

# --------------------------------------
# Load Dataset
# --------------------------------------
df = pd.read_csv("Dataset/PJME_hourly.csv")

# Datetime processing
df["Datetime"] = pd.to_datetime(df["Datetime"])
df = df.sort_values("Datetime")

# --------------------------------------
# Time Features
# --------------------------------------
df["year"] = df["Datetime"].dt.year
df["month"] = df["Datetime"].dt.month
df["day"] = df["Datetime"].dt.day
df["hour"] = df["Datetime"].dt.hour
df["weekday"] = df["Datetime"].dt.weekday

# --------------------------------------
# Lag Features
# --------------------------------------
df["lag_1"] = df["PJME_MW"].shift(1)
df["lag_24"] = df["PJME_MW"].shift(24)
df["lag_168"] = df["PJME_MW"].shift(168)

df = df.dropna().reset_index(drop=True)

# --------------------------------------
# Feature Sets (2 → 8 features)
# --------------------------------------
feature_sets = {
    "2_features": ["hour", "lag_1"],
    "3_features": ["hour", "lag_1", "lag_24"],
    "4_features": ["hour", "weekday", "lag_1", "lag_24"],
    "5_features": ["month", "hour", "weekday", "lag_1", "lag_24"],
    "6_features": ["month", "day", "hour", "weekday", "lag_1", "lag_24"],
    "7_features": ["month", "day", "hour", "weekday", "lag_1", "lag_24", "lag_168"],
    "8_features": ["year", "month", "day", "hour", "weekday", "lag_1", "lag_24", "lag_168"],
}

# --------------------------------------
# Train-Test Splits
# --------------------------------------
splits = {
    "70-30": 0.70,
    "80-20": 0.80,
    "90-10": 0.90,
    "95-05": 0.95
}

# --------------------------------------
# Run Experiments
# --------------------------------------
rows = []

for feature_name, features in feature_sets.items():
    X = df[features]
    y = df["PJME_MW"]

    for split_name, split_ratio in splits.items():
        split_index = int(len(df) * split_ratio)

        X_train = X.iloc[:split_index]
        X_test  = X.iloc[split_index:]
        y_train = y.iloc[:split_index]
        y_test  = y.iloc[split_index:]

        model = RandomForestRegressor(
            n_estimators=300,
            random_state=42,
            n_jobs=-1
        )

        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        rmse = np.sqrt(mean_squared_error(y_test, preds))

        rows.append({
            "Feature_Set": feature_name,
            "Feature_Count": len(features),
            "Split": split_name,
            "Train_Size": split_ratio,
            "Test_Size": 1 - split_ratio,
            "RMSE": rmse
        })

        print(f"{feature_name} | Split {split_name} | RMSE: {rmse:.2f}")

# --------------------------------------
# Results Table
# --------------------------------------
results_df = pd.DataFrame(rows)
results_df = results_df.sort_values(["Feature_Count", "Split"]).reset_index(drop=True)

print("\nFinal Results Table:")
print(results_df)

# Save full results
results_df.to_csv("Result/rmse_results_all.csv", index=False)

# --------------------------------------
# Pivot Table (Features vs Splits)
# --------------------------------------
pivot_table = results_df.pivot(index="Feature_Set", columns="Split", values="RMSE")
print("\nPivot Table:")
print(pivot_table)

pivot_table.to_csv("Result/rmse_pivot_table.csv")

# --------------------------------------
# Graph 1: RMSE vs Split (per Feature Set)
# --------------------------------------
plt.figure(figsize=(10,6))

for feature_name in results_df["Feature_Set"].unique():
    subset = results_df[results_df["Feature_Set"] == feature_name]
    plt.plot(subset["Split"], subset["RMSE"], marker='o', label=feature_name)

plt.title("RMSE Comparison: Feature Sets vs Data Splits")
plt.xlabel("Train-Test Split")
plt.ylabel("RMSE")
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig("Result/rmse_vs_split.png", dpi=300)
plt.show()

# --------------------------------------
# Graph 2: RMSE vs Feature Count
# --------------------------------------
avg_rmse = results_df.groupby("Feature_Count")["RMSE"].mean().reset_index()

plt.figure(figsize=(8,5))
plt.plot(avg_rmse["Feature_Count"], avg_rmse["RMSE"], marker='o')

plt.title("Average RMSE vs Number of Features")
plt.xlabel("Number of Features")
plt.ylabel("Average RMSE")
plt.grid(True)
plt.tight_layout()


plt.show()

