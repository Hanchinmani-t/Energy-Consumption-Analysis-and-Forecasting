# %% notebook cell 1
import pandas as pd
import matplotlib.pyplot as plt


data = pd.read_csv("Dataset/PJME_hourly.csv")

data.head()

# %% notebook cell 2
os.listdir("Dataset")

# %% notebook cell 3
import os

# %% notebook cell 4
os.listdir("Dataset")

# %% notebook cell 5
import pandas as pd
import matplotlib.pyplot as plt

data = pd.read_csv("Dataset/PJME_hourly.csv")

data.head()

# %% notebook cell 6

data['Datetime'] = pd.to_datetime(data['Datetime'])
data.set_index('Datetime', inplace=True)

data.head()

# %% notebook cell 7
plt.figure(figsize=(12,6))
plt.plot(data.index, data['PJME_MW'])
plt.title("Hourly Energy Consumption Trend")
plt.xlabel("Year")
plt.ylabel("Energy Consumption (MW)")
plt.show()

# %% notebook cell 8
plt.figure(figsize=(12,6))
plt.plot(data.index, data['PJME_MW'])
plt.title("Hourly Energy Consumption Trend")
plt.xlabel("Year")
plt.ylabel("Energy Consumption (MW)")

plt.savefig("Result/energy_consumption_trend.png")
plt.show()

# %% notebook cell 9
# Session 4 – Feature Engineering and Linear Regression

import pandas as pd

df = pd.read_csv("Dataset/PJME_hourly.csv")
df['Datetime'] = pd.to_datetime(df['Datetime'])
df.set_index('Datetime', inplace=True)

df.head()

# %% notebook cell 10
df['year'] = df.index.year
df['month'] = df.index.month
df['day'] = df.index.day
df['hour'] = df.index.hour

df.head()

# %% notebook cell 11
X = df[['year', 'month', 'day', 'hour']]
y = df['PJME_MW']

# %% notebook cell 14
y_pred = lr_model.predict(X_test)

# %% notebook cell 15
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)

mae, mse, rmse

# %% notebook cell 16
import matplotlib.pyplot as plt

plt.figure(figsize=(12,5))
plt.plot(y_test.values[:500], label='Actual')
plt.plot(y_pred[:500], label='Predicted')
plt.title("Actual vs Predicted Energy Consumption")
plt.xlabel("Time Index")
plt.ylabel("Energy Consumption (MW)")
plt.legend()

plt.savefig("Result/session4_actual_vs_predicted.png")
plt.show()

# %% notebook cell 17
# Session 5 – Advanced Machine Learning Models and Performance Comparison


# %% notebook cell 18
from sklearn.ensemble import RandomForestRegressor

rf_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train, y_train)

# %% notebook cell 19
rf_pred = rf_model.predict(X_test)

# %% notebook cell 20
X = df[['year', 'month', 'day', 'hour']]
y = df['PJME_MW']

# %% notebook cell 21
import pandas as pd

df = pd.read_csv("Dataset/PJME_hourly.csv")

df['Datetime'] = pd.to_datetime(df['Datetime'])
df.set_index('Datetime', inplace=True)

df.head()

# %% notebook cell 22
df['year'] = df.index.year
df['month'] = df.index.month
df['day'] = df.index.day
df['hour'] = df.index.hour

df.head()

# %% notebook cell 23
X = df[['year', 'month', 'day', 'hour']]
y = df['PJME_MW']

# %% notebook cell 24
split_index = int(len(df) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

# %% notebook cell 25
from sklearn.ensemble import RandomForestRegressor

rf_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train, y_train)

# %% notebook cell 26
rf_pred = rf_model.predict(X_test)

# %% notebook cell 27
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

rf_mae = mean_absolute_error(y_test, rf_pred)
rf_mse = mean_squared_error(y_test, rf_pred)
rf_rmse = np.sqrt(rf_mse)

rf_mae, rf_rmse

# %% notebook cell 28
print("Linear Regression RMSE:", rmse)
print("Random Forest RMSE:", rf_rmse)

# %% notebook cell 29
from sklearn.linear_model import LinearRegression

# Train Linear Regression again
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)

# Predict
y_pred = lr_model.predict(X_test)

# Evaluate
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)

mae, rmse

# %% notebook cell 30
print("Linear Regression RMSE:", rmse)
print("Random Forest RMSE:", rf_rmse)

# %% notebook cell 31
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

rf_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train, y_train)

rf_predictions = rf_model.predict(X_test)

rf_mae = mean_absolute_error(y_test, rf_predictions)
rf_mse = mean_squared_error(y_test, rf_predictions)
rf_rmse = np.sqrt(rf_mse)

print("Random Forest MAE:", rf_mae)
print("Random Forest MSE:", rf_mse)
print("Random Forest RMSE:", rf_rmse)

# %% notebook cell 32
import matplotlib.pyplot as plt

plt.figure(figsize=(12,6))
plt.plot(y_test.values[:500], label="Actual")
plt.plot(rf_predictions[:500], label="RF Predicted")
plt.legend()
plt.title("Actual vs Random Forest Prediction")
plt.show()

# %% notebook cell 33
import matplotlib.pyplot as plt

plt.figure(figsize=(12,6))
plt.plot(y_test.values[:500], label="Actual")
plt.plot(rf_predictions[:500], label="RF Predicted")
plt.legend()
plt.title("Actual vs Random Forest Prediction")
plt.show()
plt.savefig("Result/session5_actual_vs_RF_predicted.png")

# %% notebook cell 34
import pandas as pd

importance = rf_model.feature_importances_

pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": importance
}).sort_values(by="Importance", ascending=False)

# %% notebook cell 35
df["lag_1"] = df["PJME_MW"].shift(1)
df["lag_24"] = df["PJME_MW"].shift(24)
df["lag_168"] = df["PJME_MW"].shift(168)

# %% notebook cell 36
df = df.dropna()
features = ["year", "month", "day", "hour",
            "lag_1", "lag_24", "lag_168"]

X = df[features]
y = df["PJME_MW"]
split_index = int(len(df) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]
rf_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train, y_train)

rf_predictions = rf_model.predict(X_test)

# %% notebook cell 37
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

rf_mae = mean_absolute_error(y_test, rf_predictions)
rf_rmse = np.sqrt(mean_squared_error(y_test, rf_predictions))

print("New RF MAE:", rf_mae)
print("New RF RMSE:", rf_rmse)

# %% notebook cell 38
df = df.dropna()
rf_model.fit(X_train, y_train)
rf_predictions = rf_model.predict(X_test)

# %% notebook cell 39
# Drop NaN after lag creation
df = df.dropna()

features = ["year", "month", "day", "hour",
            "lag_1", "lag_24", "lag_168"]

X = df[features]
y = df["PJME_MW"]

split_index = int(len(df) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

rf_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train, y_train)

rf_predictions = rf_model.predict(X_test)

from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

rf_mae = mean_absolute_error(y_test, rf_predictions)
rf_rmse = np.sqrt(mean_squared_error(y_test, rf_predictions))

print("New RF MAE:", rf_mae)
print("New RF RMSE:", rf_rmse)

# %% notebook cell 40
importance = rf_model.feature_importances_

pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": importance
}).sort_values(by="Importance", ascending=False)

# %% notebook cell 41
import matplotlib.pyplot as plt

plt.figure(figsize=(12,6))
plt.plot(y_test.values[:500], label="Actual")
plt.plot(rf_predictions[:500], label="RF Predicted")
plt.legend()
plt.title("Actual vs Random Forest Prediction")
plt.xlabel("Time Index")
plt.ylabel("Energy Consumption (MW)")

plt.tight_layout()

plt.savefig("rf_actual_vs_predicted.png", dpi=300)
plt.show()

# %% notebook cell 42
features_no_lag = ["year", "month", "day", "hour"]

X_no_lag = df[features_no_lag]
y_no_lag = df["PJME_MW"]

split_index = int(len(df) * 0.8)

X_train_no_lag = X_no_lag.iloc[:split_index]
X_test_no_lag = X_no_lag.iloc[split_index:]

y_train_no_lag = y_no_lag.iloc[:split_index]
y_test_no_lag = y_no_lag.iloc[split_index:]

# %% notebook cell 43
from sklearn.ensemble import RandomForestRegressor

rf_no_lag = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

rf_no_lag.fit(X_train_no_lag, y_train_no_lag)

rf_no_lag_predictions = rf_no_lag.predict(X_test_no_lag)

# %% notebook cell 44
import os
import matplotlib.pyplot as plt

os.makedirs("Result", exist_ok=True)

plt.figure(figsize=(12,6))
plt.plot(y_test_no_lag.values[:500], label="Actual")
plt.plot(rf_no_lag_predictions[:500], label="RF Predicted (No Lag)")
plt.legend()
plt.title("Actual vs Random Forest Prediction (Without Lag)")
plt.xlabel("Time Index")
plt.ylabel("Energy Consumption (MW)")
plt.tight_layout()

plt.savefig("Result/session5_rf_without_lags.png", dpi=300)
plt.show()

# %% notebook cell 45
import matplotlib.pyplot as plt
import os

# RMSE values
models = ["Linear Regression", 
          "Random Forest (No Lag)", 
          "Random Forest (With Lag)"]

rmse_values = [5808, 5472, 661]

os.makedirs("Result", exist_ok=True)

plt.figure(figsize=(10,6))
bars = plt.bar(models, rmse_values)

plt.title("Model Performance Comparison (RMSE)")
plt.ylabel("RMSE")
plt.xticks(rotation=20)

# Add value labels on bars
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2,
             height,
             f'{height}',
             ha='center',
             va='bottom')

plt.tight_layout()
plt.savefig("Result/session5_rmse_comparison.png", dpi=300)
plt.show()

# %% notebook cell 46
70-30 DATA SPLIT

# %% notebook cell 47
split_index = int(len(df) * 0.7)

X_train_70 = X.iloc[:split_index]
X_test_70 = X.iloc[split_index:]

y_train_70 = y.iloc[:split_index]
y_test_70 = y.iloc[split_index:]

rf_70 = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

rf_70.fit(X_train_70, y_train_70)

pred_70 = rf_70.predict(X_test_70)

from sklearn.metrics import mean_squared_error
import numpy as np

rmse_70 = np.sqrt(mean_squared_error(y_test_70, pred_70))
print("RMSE (70-30):", rmse_70)

# %% notebook cell 48
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

df = pd.read_csv("PJME_hourly.csv")


# Create lag features
df["lag_1"] = df["PJME_MW"].shift(1)
df["lag_24"] = df["PJME_MW"].shift(24)
df["lag_168"] = df["PJME_MW"].shift(168)

df = df.dropna()

features = ["year", "month", "day", "hour",
            "lag_1", "lag_24", "lag_168"]

X = df[features]
y = df["PJME_MW"]

# %% notebook cell 49
def evaluate_split(split_ratio):
    
    split_index = int(len(X) * split_ratio)
    
    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]
    
    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]
    
    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    
    return rmse

# %% notebook cell 50
print(os.listdir())

# %% notebook cell 51
df = pd.read_csv("Dataset/PJME_hourly.csv")

# %% notebook cell 52
print(os.getcwd())

# %% notebook cell 53
print(os.getcwd())

# %% notebook cell 54
print(os.listdir())

# %% notebook cell 55
import pandas as pd

df = pd.read_csv("Dataset/PJME_hourly.csv")
print("Dataset loaded successfully.")

# %% notebook cell 56
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

df = pd.read_csv("Dataset/PJME_hourly.csv")

# %% notebook cell 57
df["Datetime"] = pd.to_datetime(df["Datetime"])
df = df.sort_values("Datetime")

df["year"] = df["Datetime"].dt.year
df["month"] = df["Datetime"].dt.month
df["day"] = df["Datetime"].dt.day
df["hour"] = df["Datetime"].dt.hour

# %% notebook cell 58
df["lag_1"] = df["PJME_MW"].shift(1)
df["lag_24"] = df["PJME_MW"].shift(24)
df["lag_168"] = df["PJME_MW"].shift(168)

df = df.dropna()

# %% notebook cell 59
features = ["year", "month", "day", "hour",
            "lag_1", "lag_24", "lag_168"]

X = df[features]
y = df["PJME_MW"]

# %% notebook cell 60
def evaluate_split(split_ratio):
    
    split_index = int(len(X) * split_ratio)
    
    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]
    
    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]
    
    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    
    return rmse

# %% notebook cell 61
rmse_70 = evaluate_split(0.7)
rmse_80 = evaluate_split(0.8)
rmse_90 = evaluate_split(0.9)

print("RMSE (70-30):", rmse_70)
print("RMSE (80-20):", rmse_80)
print("RMSE (90-10):", rmse_90)

# %% notebook cell 62
def evaluate_trees(n_trees, split_ratio=0.8):
    
    split_index = int(len(X) * split_ratio)
    
    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]
    
    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]
    
    model = RandomForestRegressor(
        n_estimators=n_trees,
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    
    return rmse
    

# %% notebook cell 63
tree_values = [10, 30, 50, 100, 200, 300]

rmse_results = []

for trees in tree_values:
    rmse = evaluate_trees(trees)
    rmse_results.append(rmse)
    print(f"Trees: {trees}, RMSE: {rmse}")

# %% notebook cell 64
import pandas as pd

tree_comparison = pd.DataFrame({
    "Number of Trees": tree_values,
    "RMSE": rmse_results
})

tree_comparison

# %% notebook cell 65
import matplotlib.pyplot as plt

plt.figure(figsize=(8,5))
plt.plot(tree_values, rmse_results, marker='o')
plt.title("RMSE vs Number of Trees")
plt.xlabel("Number of Trees")
plt.ylabel("RMSE")
plt.grid(True)
plt.tight_layout()
plt.show()

# %% notebook cell 66
import matplotlib.pyplot as plt

def plot_split(split_ratio):
    
    split_index = int(len(X) * split_ratio)
    
    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]
    
    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]
    
    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    
    plt.figure(figsize=(10,5))
    plt.plot(y_test.values[:500], label="Actual")
    plt.plot(predictions[:500], label="Predicted")
    plt.title(f"Actual vs Predicted (Split {int(split_ratio*100)}-{int((1-split_ratio)*100)})\nRMSE = {rmse:.2f}")
    plt.legend()
    plt.tight_layout()
    plt.show()
    
    return rmse

# %% notebook cell 67
rmse_70 = plot_split(0.7)
rmse_80 = plot_split(0.8)
rmse_90 = plot_split(0.9)

# %% notebook cell 68
import matplotlib.pyplot as plt

plt.figure(figsize=(8,5))
plt.plot(tree_values, rmse_results, marker='o')
plt.title("RMSE vs Number of Trees")
plt.xlabel("Number of Trees")
plt.ylabel("RMSE")
plt.grid(True)
plt.tight_layout()
plt.savefig("Result/rmse_vs_trees.png", dpi=300)
plt.show()

# %% notebook cell 69
import matplotlib.pyplot as plt

def save_split_graph(split_ratio):
    
    split_index = int(len(X) * split_ratio)
    
    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]
    
    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]
    
    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    
    plt.figure(figsize=(10,5))
    plt.plot(y_test.values[:500], label="Actual")
    plt.plot(predictions[:500], label="Predicted")
    plt.title(f"Actual vs Predicted ({int(split_ratio*100)}-{int((1-split_ratio)*100)} Split)\nRMSE = {rmse:.2f}")
    plt.xlabel("Time Index")
    plt.ylabel("Energy Consumption (MW)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    
    filename = f"Result/split_{int(split_ratio*100)}_{int((1-split_ratio)*100)}.png"
    plt.savefig(filename, dpi=300)   # High quality for report
    plt.show()
    
    print("Saved:", filename)

# %% notebook cell 70
save_split_graph(0.7)
save_split_graph(0.8)
save_split_graph(0.9)
