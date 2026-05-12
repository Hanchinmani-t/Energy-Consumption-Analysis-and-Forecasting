# %% notebook cell 1
# ======================================
# RF vs XGBoost Comparison
# ======================================

import pandas as pd
import matplotlib.pyplot as plt

# --------------------------------------
# Load Results
# --------------------------------------
rf_df = pd.read_csv("Result/full_results.csv")
xgb_df = pd.read_excel("Result_XGB/xgb_results.xlsx")

# --------------------------------------
# Get BEST rows from each
# --------------------------------------
rf_best = rf_df.loc[rf_df["Test_RMSE"].idxmin()]
xgb_best = xgb_df.loc[xgb_df["Test_RMSE"].idxmin()]

# --------------------------------------
# Create Comparison Table
# --------------------------------------
comparison_df = pd.DataFrame([
    {
        "Model": "Random Forest",
        "Feature_Set": rf_best["Feature_Set"],
        "Split": rf_best["Split"],
        "Train_RMSE": rf_best["Train_RMSE"],
        "Test_RMSE": rf_best["Test_RMSE"],
        "RMSE_Gap": rf_best["RMSE_Gap"]
    },
    {
        "Model": "XGBoost",
        "Feature_Set": xgb_best["Feature_Set"],
        "Split": xgb_best["Split"],
        "Train_RMSE": xgb_best["Train_RMSE"],
        "Test_RMSE": xgb_best["Test_RMSE"],
        "RMSE_Gap": xgb_best["RMSE_Gap"]
    }
])

# Save Excel
comparison_df.to_excel("Result/model_comparison.xlsx", index=False)

print("\n🔥 MODEL COMPARISON:")
print(comparison_df)

# --------------------------------------
# Plot Comparison
# --------------------------------------
plt.figure()

plt.bar(comparison_df["Model"], comparison_df["Test_RMSE"])
plt.title("Model Comparison (Test RMSE)")
plt.ylabel("RMSE")
plt.grid(axis='y')

plt.savefig("Result/model_comparison_plot.png", dpi=300)
plt.show()
