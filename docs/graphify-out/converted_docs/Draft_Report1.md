<!-- converted from Report/Draft_Report1.docx -->

ENERGY CONSUMPTION ANALYSIS AND FORECASTING

1. ABSTRACT

Energy consumption forecasting plays a critical role in modern power system management, enabling efficient load balancing, resource allocation, and cost optimization. With increasing demand for electricity and variability in consumption patterns, accurate forecasting has become essential for ensuring reliability and sustainability.

This project focuses on predicting hourly energy consumption using machine learning techniques applied to timeseries data. Three models were implemented: Linear Regression, Random Forest, and XGBoost. The models were evaluated using Root Mean Square Error (RMSE) and Mean Absolute Percentage Error (MAPE) to assess both absolute and relative performance.

The study highlights the importance of feature engineering, particularly the use of lag and rolling features, in capturing temporal dependencies. Among the models, XGBoost achieved the best performance with the lowest RMSE and MAPE, along with improved generalization. The results demonstrate that advanced ensemble methods significantly outperform traditional

2. INTRODUCTION

Energy consumption forecasting is a fundamental problem in power systems engineering and smart grid management. Accurate predictions help utilities plan generation, avoid overloading, and reduce operational costs. Traditional forecasting methods, such as statistical and linear models, often fail to capture the complex and dynamic patterns present in energy consumption data.

With the advancement of machine learning, datadriven approaches have become increasingly popular for forecasting tasks. Machine learning models can automatically learn patterns from historical data and adapt to nonlinear relationships and seasonal variations.

This project explores the application of machine learning techniques for energy consumption forecasting. It emphasizes the role of feature engineering and compares the performance of different models to identify the most effective approach.

3. OBJECTIVE

The primary objectives of this project are:

To develop predictive models for hourly energy consumption

To analyze the impact of feature engineering on model performance

To compare different machine learning algorithms

To evaluate models using both RMSE (absolute error) and MAPE (percentage error)

To identify the most accurate and reliable model for forecasting

4. DATASET DESCRIPTION

The dataset used in this project consists of hourly energy consumption data for the PJME (PJM East) region.

Features included:

Datetime: Timestamp representing each hourly observation

PJME_MW: Energy consumption measured in Megawatts (MW)

The dataset spans multiple years, allowing the models to capture longterm trends, seasonal patterns, and daily variations in energy usage.

5. DATA PREPROCESSING AND FEATURE ENGINEERING

5.1 Datetime Processing

The Datetime column was converted into a proper datetime format and the dataset was sorted chronologically to preserve the temporal order of observations. Maintaining sequence order is crucial in timeseries analysis

5.2 TimeBased Feature Extraction

Several features were extracted from the Datetime column:

Year: Captures longterm trends

Month: Captures seasonal variations

Day: Captures daily variations

Hour: Captures intraday patterns

Weekday: Captures weekly behavior

These features help the model understand periodic patterns in energy consumption.

5.3 Lag Features (Temporal Dependency Modeling)

Lag features were created to capture historical dependencies:

lag_1: Previous hour consumption

lag_24: Consumption at the same hour on the previous day

lag_168: Consumption at the same hour one week earlier

Lag features are essential in timeseries forecasting as they provide past information to predict future values.

5.4 Rolling Features

To capture shortterm trends and variability, rolling statistics were computed:

Rolling Mean (24 hours): Represents average consumption over a day

Rolling Standard Deviation (24 hours): Represents variation over a day

These features help the model understand local trends and fluctuations.

5.5 Data Cleaning

Lag and rolling operations introduce missing values at the beginning of the dataset. These rows were removed to ensure model training on valid data.

6. EVALUATION METRICS

6.1 Root Mean Square Error (RMSE)

RMSE measures the average magnitude of prediction errors in Megawatts (MW). It penalizes larger errors more heavily, making it sensitive to outliers.

Lower RMSE indicates better model performance.

6.2 Mean Absolute Percentage Error (MAPE)

MAPE measures prediction error as a percentage of actual values. It provides an intuitive understanding of model accuracy.

Lower MAPE indicates better relative performance.

6.3 Generalization Gap

Generalization Gap = Test RMSE  Train RMSE

This metric helps identify overfitting. A large gap indicates that the model performs well on training data but poorly on unseen data.

7. MODEL 1: LINEAR REGRESSION

Linear Regression was used as a baseline model. It assumes a linear relationship between input features and the target variable.

Results:

RMSE ≈ 5808

MAPE ≈ 50%

Analysis:

The model performed poorly because energy consumption data is highly nonlinear and influenced by seasonal and temporal patterns. Linear Regression was unable to capture these complexities, resulting in severe underfitting.

8. MODEL 2: RANDOM FOREST

Random Forest is an ensemble learning method based on decision trees. It can capture nonlinear relationships and interactions between features.

Initial Model (without lag features):

RMSE ≈ 5472

Improved Model (with lag features):

RMSE ≈ 661

MAPE ≈ 6–8%

Analysis:

The introduction of lag features significantly improved performance by incorporating temporal information. However, the model showed signs of overfitting, as indicated by a large generalization gap.

9. MODEL 3: XGBOOST

XGBoost (Extreme Gradient Boosting) is an advanced ensemble technique that builds trees sequentially, where each tree corrects the errors of the previous ones.

Best Configuration:

Feature Set: 9 features

Split: 9010

Results:

RMSE ≈ 458

MAPE ≈ 4–5%

Gap ≈ 67

Analysis:

XGBoost achieved the best performance due to its ability to learn complex patterns and interactions. It effectively utilized lag and rolling features and demonstrated strong generalization.

Table 10: Model Comparison

Model

RMSE (MW)

MAPE (%)

Observation

Linear Regression

5808

~50%

Severe Underfitting

Random Forest

661

~6–8%

Improved but Overfitting

XGBoost

458

~4–5%

Best Performance

11. VISUALIZATION AND ANALYSIS

Several visualizations were used to evaluate model performance:

RMSE comparison across models and splits

MAPE comparison

Average RMSE bar chart

Actual vs Predicted plots

Residual plots and distributions

The Actual vs Predicted graph showed that XGBoost closely follows real energy consumption trends. Residual analysis indicated that errors are randomly distributed, confirming good model fit.

12. KEY FINDINGS

Feature engineering is crucial for timeseries prediction

Lag features dramatically improve performance

Linear models are not suitable for complex timeseries data

Ensemble models provide better accuracy

XGBoost outperforms other models due to boosting

Generalization gap is important to evaluate model reliability

13. CONCLUSION

This project successfully demonstrated the application of machine learning models for energy consumption forecasting. Linear Regression was used as a baseline but failed due to its simplicity.

Random Forest improved performance significantly after introducing lag features but suffered from overfitting.

XGBoost emerged as the best model, achieving the lowest RMSE and MAPE while maintaining strong generalization. It effectively captured complex temporal patterns and provided accurate predictions

14. FUTURE WORK

Implementation of LSTM and deep learning models

Hyperparameter tuning for further improvement

Crossvalidation for robustness

Inclusion of external factors such as weather and holidays

15. FINAL STATEMENT

XGBoost provided superior accuracy and generalization compared to Random Forest and Linear Regression, making it the most effective model for energy consumption forecasting in this study.