from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from xgboost import XGBRegressor


ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "raw" / "PJME_hourly.csv"
OUTPUT_DIR = ROOT / "results" / "experiments" / "Final_Result"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))


def mape(y_true, y_pred):
    safe_y_true = np.where(y_true == 0, 1e-8, y_true)
    return np.mean(np.abs((safe_y_true - y_pred) / safe_y_true)) * 100


def load_data():
    df = pd.read_csv(DATA_FILE)
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df = df.sort_values("Datetime").reset_index(drop=True)

    df["month"] = df["Datetime"].dt.month
    df["day"] = df["Datetime"].dt.day
    df["hour"] = df["Datetime"].dt.hour
    df["weekday"] = df["Datetime"].dt.weekday

    df["lag_1"] = df["PJME_MW"].shift(1)
    df["lag_24"] = df["PJME_MW"].shift(24)
    df["lag_168"] = df["PJME_MW"].shift(168)
    df["rolling_mean_24"] = df["PJME_MW"].rolling(24).mean()
    df["rolling_std_24"] = df["PJME_MW"].rolling(24).std()

    return df.dropna().reset_index(drop=True)


def save_line_chart(df, value_column, filename, title, ylabel):
    plt.figure()

    for model in df["Model"].unique():
        subset = df[df["Model"] == model]
        plt.plot(subset["Split"], subset[value_column], marker="o", label=model)

    plt.title(title)
    plt.xlabel("Train-Test Split")
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid()
    plt.savefig(OUTPUT_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close()


def main():
    df = load_data()
    target = "PJME_MW"
    features = [
        "month",
        "day",
        "hour",
        "weekday",
        "lag_1",
        "lag_24",
        "lag_168",
        "rolling_mean_24",
        "rolling_std_24",
    ]
    splits = {
        "70-30": 0.70,
        "80-20": 0.80,
        "90-10": 0.90,
        "95-05": 0.95,
    }

    results = []

    for split_name, ratio in splits.items():
        idx = int(len(df) * ratio)
        X = df[features]
        y = df[target]

        X_train, X_test = X.iloc[:idx], X.iloc[idx:]
        y_train, y_test = y.iloc[:idx], y.iloc[idx:]

        lr = LinearRegression()
        lr.fit(X_train, y_train)
        lr_pred = lr.predict(X_test)
        results.append(
            {
                "Model": "Linear Regression",
                "Split": split_name,
                "RMSE": rmse(y_test, lr_pred),
                "MAPE (%)": mape(y_test, lr_pred),
            }
        )

        rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=1)
        rf.fit(X_train, y_train)
        rf_pred = rf.predict(X_test)
        results.append(
            {
                "Model": "Random Forest",
                "Split": split_name,
                "RMSE": rmse(y_test, rf_pred),
                "MAPE (%)": mape(y_test, rf_pred),
            }
        )

        xgb = XGBRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=1,
        )
        xgb.fit(X_train, y_train)
        xgb_pred = xgb.predict(X_test)
        results.append(
            {
                "Model": "XGBoost",
                "Split": split_name,
                "RMSE": rmse(y_test, xgb_pred),
                "MAPE (%)": mape(y_test, xgb_pred),
            }
        )

    final_df = pd.DataFrame(results)
    final_df["Accuracy (%)"] = 100 - final_df["MAPE (%)"]
    final_df = final_df.sort_values(["Model", "RMSE"]).reset_index(drop=True)

    final_df.to_csv(OUTPUT_DIR / "final_comparison.csv", index=False)
    final_df.to_excel(OUTPUT_DIR / "final_comparison.xlsx", index=False)
    final_df.pivot(index="Model", columns="Split", values="RMSE").to_excel(
        OUTPUT_DIR / "pivot_rmse.xlsx"
    )
    final_df.pivot(index="Model", columns="Split", values="MAPE (%)").to_excel(
        OUTPUT_DIR / "pivot_mape.xlsx"
    )

    save_line_chart(
        final_df,
        "RMSE",
        "rmse_comparison.png",
        "RMSE Comparison Across Models",
        "RMSE (MW)",
    )
    save_line_chart(
        final_df,
        "MAPE (%)",
        "mape_comparison.png",
        "MAPE Comparison Across Models",
        "MAPE (%)",
    )

    plt.figure()
    final_df.groupby("Model")["RMSE"].mean().plot(kind="bar")
    plt.title("Average RMSE by Model")
    plt.ylabel("RMSE (MW)")
    plt.grid(axis="y")
    plt.savefig(OUTPUT_DIR / "avg_rmse_bar.png", dpi=300, bbox_inches="tight")
    plt.close()

    best_split = 0.90
    idx = int(len(df) * best_split)
    X = df[features]
    y = df[target]
    X_train, X_test = X.iloc[:idx], X.iloc[idx:]
    y_train, y_test = y.iloc[:idx], y.iloc[idx:]

    xgb = XGBRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=1,
    )
    xgb.fit(X_train, y_train)
    y_pred = xgb.predict(X_test)

    prediction_df = pd.DataFrame(
        {
            "Datetime": df.loc[idx:, "Datetime"].reset_index(drop=True),
            "Actual": y_test.reset_index(drop=True),
            "Predicted": pd.Series(y_pred),
            "Error": y_test.reset_index(drop=True) - pd.Series(y_pred),
        }
    )
    prediction_df.to_csv(OUTPUT_DIR / "xgb_predictions_90_10.csv", index=False)

    plt.figure(figsize=(12, 5))
    plt.plot(y_test.values[:200], label="Actual")
    plt.plot(y_pred[:200], label="Predicted")
    plt.title("Actual vs Predicted Energy Consumption (XGBoost)")
    plt.xlabel("Time")
    plt.ylabel("Energy (MW)")
    plt.legend()
    plt.grid()
    plt.savefig(OUTPUT_DIR / "actual_vs_predicted.png", dpi=300, bbox_inches="tight")
    plt.close()

    residuals = y_test.values - y_pred

    plt.figure(figsize=(10, 5))
    plt.scatter(y_pred, residuals, alpha=0.5)
    plt.axhline(0, linestyle="--")
    plt.title("Residual Plot (XGBoost)")
    plt.xlabel("Predicted Values")
    plt.ylabel("Residuals (Actual - Predicted)")
    plt.grid()
    plt.savefig(OUTPUT_DIR / "residual_plot.png", dpi=300, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.hist(residuals, bins=50)
    plt.title("Residual Distribution")
    plt.xlabel("Residual Value")
    plt.ylabel("Frequency")
    plt.grid()
    plt.savefig(OUTPUT_DIR / "residual_histogram.png", dpi=300, bbox_inches="tight")
    plt.close()

    print("\nFINAL RESULTS:")
    print(final_df)
    print("\nProject completed successfully.")


if __name__ == "__main__":
    main()
