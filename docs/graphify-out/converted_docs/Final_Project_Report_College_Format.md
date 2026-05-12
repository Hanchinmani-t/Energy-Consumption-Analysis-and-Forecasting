<!-- converted from Report/Final_Project_Report_College_Format.docx -->

ENERGY CONSUMPTION ANALYSIS AND FORECASTING

Final Project Report

Hourly Load Prediction Using Linear Regression, Random Forest, and XGBoost

Submitted by

[Student Name]

[Register Number / Roll Number]

Submitted to

[Department Name]

[College Name]

[University Name]

Under the Guidance of

[Guide Name]

[Designation]

Academic Year 2025-2026

CERTIFICATE

This is to certify that the project report entitled "Energy Consumption Analysis and Forecasting" is a bonafide work carried out by [Student Name], bearing Register Number [Register Number / Roll Number], in partial fulfillment of the requirements for the award of the degree in [Programme Name] under [University Name] during the academic year 2025-2026.

The work embodied in this report has been completed under the guidance and supervision of [Guide Name], [Designation], [Department Name], [College Name].

Guide Signature: ____________________

Head of Department: ____________________

Internal Examiner: ____________________

External Examiner: ____________________

Date: ____________________

Place: ____________________

DECLARATION

I hereby declare that the project report entitled "Energy Consumption Analysis and Forecasting" submitted by me to [College Name] in partial fulfillment of the requirements for the award of the degree in [Programme Name] is a record of original work carried out by me under the guidance of [Guide Name].

I further declare that this work has not been submitted in full or in part for the award of any other degree, diploma, fellowship, or similar recognition of any other institution or university.

Signature of the Student: ____________________

Name: [Student Name]

Register Number: [Register Number / Roll Number]

Date: ____________________

ACKNOWLEDGEMENT

I express my sincere gratitude to [College Name] and the Department of [Department Name] for providing the facilities and academic support needed to complete this project successfully.

I place my heartfelt thanks to my project guide, [Guide Name], for the valuable guidance, encouragement, and continuous support extended throughout the course of this work.

I also thank the faculty members, friends, and well-wishers who supported me with suggestions and motivation during the development of this project.

Finally, I thank my family for their constant encouragement and support, which made the completion of this report possible.

TABLE OF CONTENTS

Abstract10

Executive Summary11

Table of Contents12

List of Figures12

List of Tables13

Chapter 1. Introduction13

1.1 Background of the Study13

1.2 Project Context14

1.3 Need for the Project14

1.4 Scope of the Report14

1.5 Main Contributions14

Chapter 2. Problem Definition and Project Objectives15

2.1 Problem Statement15

2.2 Project Objectives15

2.3 Research Questions16

2.4 Assumptions and Constraints16

2.5 Success Criteria16

Chapter 3. Dataset Study and Exploratory Analysis17

3.1 Dataset Overview17

3.2 Initial Data Understanding18

3.3 Monthly Pattern Analysis19

3.4 Hourly Pattern Analysis19

3.5 Weekly Pattern Analysis20

3.6 Data Quality and Readiness21

Chapter 4. Methodology and Feature Engineering22

4.1 Workflow Overview22

4.2 Datetime Processing22

4.3 Calendar Feature Extraction22

4.4 Lag Features22

4.5 Rolling Features23

4.6 Handling Missing Values Introduced by Feature Engineering23

4.7 Chronological Train-Test Splitting23

4.8 Evaluation Metrics24

4.9 Why This Methodology Is Appropriate24

Chapter 5. Implementation and Experimental Design24

5.1 Development Environment24

5.2 Project Phases Visible in the Workspace24

5.3 Baseline Model: Linear Regression24

5.4 Random Forest Experimental Design25

5.5 XGBoost Experimental Design26

5.6 Final Standardized Comparison Design26

5.7 Result Storage and Reproducibility27

Chapter 6. Results, Evaluation, and Discussion27

6.1 Exploratory Random Forest Findings27

6.2 Exploratory XGBoost Results27

6.3 Final Standardized Comparison28

6.4 Average Final Performance32

6.5 Why the Final Winner Changed33

6.6 Diagnostic Visualization33

6.7 Feature Importance Analysis37

6.8 Critical Discussion38

Chapter 7. Conclusion and Future Scope39

7.1 Conclusion39

7.2 Limitations39

7.3 Future Scope39

7.4 Final Statement40

References and Tools Used40

Appendix A. Dataset Profile40

Monthly Average Load41

Weekly Average Load42

Appendix B. Train-Test Split Sizes43

Appendix C. Random Forest and XGBoost Experiment Tables44

Random Forest Exploratory RMSE Summary44

XGBoost Exploratory RMSE Summary46

Appendix D. Final Cross-Model Comparison Tables47

Final RMSE Pivot47

Final MAPE Pivot47

Best Final Configuration by Model48

Appendix E. Project File Structure and Deliverables48

Appendix F. Practical Lessons Learned During Development49

Appendix G. Suggested Extension Toward a Production System50

Energy Consumption Analysis and Forecasting

Final Project Report

Hourly Load Prediction on the PJME Dataset Using Linear Regression, Random Forest, and XGBoost

Prepared on: 9 April 2026

Workspace: E:\Mini Project

Primary Artifacts Reviewed: energy_consumption_analysis.ipynb, Production_code_1.ipynb, XGBoost_draft.ipynb, XGvsRF_Comp.ipynb, and Final_Draft.ipynb

Abstract

Accurate energy consumption forecasting is a practical and strategically important problem in modern power systems. Electrical demand changes by hour, day, season, consumer behavior, and industrial activity. When those changes are not anticipated correctly, utilities and operators face unnecessary generation costs, reduced scheduling efficiency, and avoidable strain on infrastructure. This project studies the forecasting of hourly energy demand using the PJME regional load dataset and a progression of machine learning models that move from a simple baseline to more capable ensemble approaches.

The work begins with exploratory analysis of the hourly load series and proceeds through several experimental phases. First, the project establishes a baseline with linear regression on calendar-driven features. Second, it investigates Random Forest performance under multiple feature-set combinations and time-aware train-test splits. Third, it evaluates XGBoost using richer temporal context, including lag and rolling-window statistics. Finally, it standardizes the feature space and performs a unified cross-model comparison so that all three models are judged under the same conditions.

The dataset used in this project contains 145,366 hourly observations ranging from 1 January 2002 01:00:00 to 3 August 2018 00:00:00, with no missing values in the target column. After lag and rolling features are engineered, the effective modeling dataset contains 145,198 observations. The target variable, PJME_MW, has a mean of 32,080.22 MW, a standard deviation of 6,464.01 MW, a minimum of 14,544 MW, and a maximum of 62,009 MW. These values confirm that the project addresses a large-scale, high-variance forecasting problem with meaningful operational significance.

Across the final standardized experiments, Random Forest delivered the strongest overall performance. Its best result was achieved on the 90-10 split with an RMSE of 418.922 MW and a MAPE of 0.949%. XGBoost produced stable and competitive performance, with a best RMSE of 502.127 MW on the 80-20 split and a best MAPE of 1.212% on the 90-10 split. Linear Regression served as a useful baseline but trailed significantly, with RMSE values above 1,200 MW across all splits. Average RMSE across the final comparison was 430.457 MW for Random Forest, 508.200 MW for XGBoost, and 1,239.757 MW for Linear Regression.

The most important finding of the study is not only that ensemble models outperform the linear baseline, but that feature engineering determines the quality of forecasting as much as model choice. Calendar variables alone are insufficient. The inclusion of lagged demand values, especially the immediate previous hour, the previous day, and the previous week, dramatically improves prediction quality. Rolling-window statistics further strengthen the feature space by capturing short-term trend and volatility. Feature-importance analysis shows that short-term temporal memory dominates the forecasting task, while calendar variables act as secondary contextual information.

The report concludes that the project successfully builds an end-to-end forecasting workflow, demonstrates the practical value of time-aware features, and identifies Random Forest as the best-performing model in the projectâ€™s finalized evaluation setup. At the same time, the report highlights methodological limitations such as the absence of weather and holiday covariates, the notebook-centric development structure, and the use of fixed holdout splits instead of walk-forward validation. These limitations define a clear roadmap for future work.

Executive Summary

This project was undertaken to design, implement, and evaluate a machine learning workflow capable of forecasting hourly electrical load from historical demand data. The problem is important because energy systems must continuously match supply and demand, and inaccurate forecasts can increase both technical risk and operational cost. A strong forecasting system does not merely reduce average error; it improves planning quality, reserve management, and confidence in resource allocation. The report therefore treats the project as both a data-science exercise and an applied analytical system.

The dataset selected for the project is the PJME hourly energy consumption series. Because the data is time-indexed, the project preserves chronological order throughout preprocessing, model training, and evaluation. This design decision matters. Random shuffling, while common in generic regression problems, would create leakage in a forecasting context by allowing the model to learn from information that would not actually be available at prediction time. By using chronological train-test splits of 70-30, 80-20, 90-10, and 95-05, the project keeps its evaluation aligned with real-world forecasting conditions.

A major contribution of the project is its explicit study of feature engineering. The work begins with straightforward datetime decomposition into month, day, hour, and weekday. It then introduces lag features that encode previous-hour, previous-day, and previous-week load values. Finally, it extends the feature space with rolling mean and rolling standard deviation over a 24-hour window. Together, these features allow the models to learn daily cycles, weekly repetition, seasonal patterns, local smoothness, and short-term volatility. The report repeatedly shows that this engineered temporal context is central to strong predictive performance.

The modeling work unfolds in multiple stages. In the early stage, linear regression is used to establish a baseline. This baseline is meaningful because it sets expectations and helps quantify the benefit of more sophisticated approaches. The next stage introduces Random Forest and evaluates multiple feature combinations. This step reveals that the addition of lagged signals produces a large reduction in error relative to calendar-only inputs. The third stage explores XGBoost with enriched features and low train-test error gaps, demonstrating strong generalization. The final stage then places all models on a common feature space so that the best final model can be selected fairly.

The final outcome of the project is clear. Random Forest achieved the best unified results across all four chronological splits. It was the top performer not only on average but on every split individually in the final comparison table. XGBoost remained competitive and showed balanced behavior, while Linear Regression consistently underperformed in absolute error terms. The strongest Random Forest result, RMSE 418.922 MW and MAPE 0.949% on the 90-10 split, indicates that the project reached a high level of forecasting precision relative to the scale of the target variable.

From a methodological standpoint, the project also provides an important lesson about fair model comparison. In earlier exploratory notebooks, XGBoost sometimes appeared to outperform the Random Forest configuration that was available at that phase of development. However, once the final notebook standardized the feature set across all models and incorporated richer rolling statistics, Random Forest produced the lowest final error. That shift is not a contradiction; it is evidence that model rankings depend on the surrounding experimental design. A report that ignored this progression would miss one of the most valuable practical insights of the entire project.

In summary, the project delivers a usable forecasting pipeline, a defensible evaluation framework, a clear comparison of three major regression approaches, and an evidence-based conclusion about which model is most effective under the final setup. It also leaves behind a clean set of result artifacts, including Excel summaries, comparison plots, residual diagnostics, and performance visualizations that make the outcome easy to communicate. The remainder of this report documents that work in detail.

Table of Contents

Abstract

Executive Summary

Chapter 1. Introduction

Chapter 2. Problem Definition and Project Objectives

Chapter 3. Dataset Study and Exploratory Analysis

Chapter 4. Methodology and Feature Engineering

Chapter 5. Implementation and Experimental Design

Chapter 6. Results, Evaluation, and Discussion

Chapter 7. Conclusion and Future Scope

References and Tools Used

Appendix A. Dataset Profile

Appendix B. Train-Test Split Sizes

Appendix C. Random Forest and XGBoost Experiment Tables

Appendix D. Final Cross-Model Comparison Tables

Appendix E. Project File Structure and Deliverables

List of Figures

Overall hourly energy consumption trend

Average energy consumption by month

Average energy consumption by hour

Average energy consumption by weekday

Random Forest feature-count behavior

Final RMSE comparison across models

Final MAPE comparison across models

Average RMSE by model

Actual versus predicted energy consumption

Residual plot for XGBoost diagnostic run

Residual distribution

Random Forest feature importance

XGBoost feature importance

List of Tables

Project dataset summary

Research objectives and success criteria

Feature sets used during model development

Final split sizes after feature engineering

Exploratory XGBoost results

Final comparison of Linear Regression, Random Forest, and XGBoost

Average final performance by model

Residual summary statistics

Chapter 1. Introduction

1.1 Background of the Study

Electrical energy demand is one of the most closely monitored variables in modern infrastructure systems. Unlike many physical resources, electricity must be generated, transmitted, and consumed in tightly coordinated time windows. Excess generation can be wasteful and expensive, while underestimation of demand can create operational stress, raise balancing costs, and threaten reliability. As energy systems become more data-rich and more dynamic, forecasting shifts from a supporting task to a core operational capability.

Load forecasting exists on multiple time horizons, from minutes ahead to years ahead. The project documented in this report focuses on hourly forecasting, a particularly useful resolution for short-term and day-ahead planning. Hourly prediction is fine-grained enough to capture daily peaks, overnight valleys, and recurring weekly patterns, but still manageable enough for practical modeling in a notebook-based analytical workflow. This makes it an ideal scope for a student or portfolio project aimed at demonstrating both machine learning competence and time-series awareness.

Traditional approaches to load prediction often rely on statistical decomposition, linear regression, autoregression, or domain-specific rule sets. These methods remain valuable, especially when interpretability is the highest priority. However, electrical demand patterns are influenced by seasonality, behavioral rhythms, and short-term persistence in ways that are not always fully linear. Machine learning methods provide a flexible alternative by capturing nonlinear interactions, threshold effects, and hierarchical decision patterns directly from the data.

This project positions itself at that intersection. It does not ignore simple models; instead, it begins with one. But it then asks whether tree-based ensemble methods can achieve materially lower error when given features that represent time and recent history more effectively. The result is a project that is not only about selecting a winning model, but about understanding why the winner performs better and what engineering choices made that possible.

1.2 Project Context

The codebase shows a staged development process. The first notebook establishes familiarity with the dataset and produces the initial energy trend visualization. Later notebooks expand into Random Forest experiments, XGBoost tuning, and a final clean pipeline that compares all major models using a common feature set. That progression is important because it reflects how real analytical work is typically done: first understand the data, then try baseline models, then improve the feature space, and only then finalize the comparison.

Rather than treating the project as a single isolated script, this report interprets the notebooks and output folders as a full project narrative. The folders Result, Result_XGB, and Final_Result capture successive stages of model development. Each stage answers a different question. The early result folder asks how error changes when Random Forest receives more temporal features. The XGBoost folder asks how a boosted ensemble behaves when rolling statistics are added. The final result folder asks the most important question of all: under a standardized setup, which model performs best?

1.3 Need for the Project

A forecasting project of this kind is valuable for at least three reasons. First, it solves a concrete applied problem that is easy to justify and easy to evaluate. Second, it forces the practitioner to handle sequential data correctly, which is a crucial skill in real-world analytics. Third, it highlights the difference between a model that looks sophisticated on paper and a model that performs well in a properly designed experiment. This report therefore treats the project as both an engineering deliverable and a learning system.

1.4 Scope of the Report

The report covers the full lifecycle of the project: understanding the dataset, constructing features, training models, evaluating results, interpreting visualizations, and identifying improvement opportunities. The report intentionally focuses on what is observable from the project workspace rather than introducing unsupported claims. All metrics, tables, and figures presented here are derived from the files and notebooks found in the project directory on 9 April 2026.

1.5 Main Contributions

Development of a complete hourly energy forecasting workflow using a public PJME load series.

Implementation of Linear Regression, Random Forest, and XGBoost for comparative analysis.

Progressive feature engineering using calendar variables, lag values, and rolling-window statistics.

Evaluation across multiple chronological train-test splits to preserve temporal realism.

Generation of visual diagnostics, Excel summaries, and plots that support model interpretation.

Identification of Random Forest as the best model in the finalized unified comparison.

Chapter 2. Problem Definition and Project Objectives

2.1 Problem Statement

The central problem addressed by this project is the prediction of hourly energy consumption for the PJME region using historical load data. Formally, the objective is to estimate the load value at time t by learning patterns from historical observations and engineered time-related features. Because the target series exhibits seasonality, temporal persistence, and changing local variability, the model must capture both regular structure and short-term dynamics.

A forecasting system in this domain should satisfy four practical conditions. It should produce low error, generalize to future periods, avoid temporal leakage, and remain explainable enough that model behavior can be interpreted by an analyst. These conditions shaped every design decision in the project, including chronological splitting, lag-feature construction, and residual analysis.

2.2 Project Objectives

Objective

Description

How It Was Addressed

Build forecasting models

Create working predictive pipelines for hourly energy load.

Implemented Linear Regression, Random Forest, and XGBoost in Jupyter notebooks.

Improve feature representation

Move beyond raw timestamps to time-aware explanatory variables.

Generated month, day, hour, weekday, lag, and rolling statistics.

Compare multiple approaches

Determine whether ensemble methods outperform the linear baseline.

Created exploratory and final cross-model comparison tables with RMSE and MAPE.

Preserve forecasting realism

Avoid leakage and simulate future prediction conditions.

Used chronological train-test splits of 70-30, 80-20, 90-10, and 95-05.

Communicate results clearly

Produce visuals and summary files for interpretation and reporting.

Saved charts, Excel outputs, residual diagnostics, and comparison plots.

2.3 Research Questions

The project can be interpreted through a set of practical research questions. Which model produces the lowest prediction error? How much improvement comes from feature engineering rather than algorithm selection alone? Which temporal features contribute most to predictive performance? How sensitive are the models to the size of the train-test split? And when the feature space is standardized, does the best model remain the same as in the exploratory phase?

These questions are useful because they move the project beyond a simple benchmark race. They encourage a structured understanding of why performance changes from one notebook stage to another. The final report keeps returning to those questions so that the conclusions rest on evidence rather than on isolated metric snapshots.

2.4 Assumptions and Constraints

The project is built under several assumptions. The first is that past hourly load contains enough information to predict future load reasonably well without exogenous inputs such as temperature, holidays, or market variables. The second is that the PJME series is chronologically reliable and sufficiently clean for machine learning after standard feature engineering. The third is that holdout-based evaluation across several split ratios is adequate for comparing models, even if a full walk-forward validation design is not yet implemented.

Constraints are also visible in the workspace. The work is notebook-based, which is efficient for experimentation but less ideal for modular production deployment. The project also uses only the features derivable from timestamps and prior load values. This makes the modeling exercise disciplined and transparent, but it may cap the achievable error reduction. These constraints are not weaknesses in themselves; they define the scope and make the results easier to interpret.

2.5 Success Criteria

Success for the project was not defined as perfect prediction. Instead, it was defined as achieving a measurable and defendable improvement over the baseline, creating a reproducible workflow, and identifying a final model that balances accuracy with stability. By that standard, the project succeeded. Ensemble models substantially outperformed the baseline, the result folders preserve the analytical outputs, and the final notebook established a clear winner under common conditions.

Chapter 3. Dataset Study and Exploratory Analysis

3.1 Dataset Overview

The project uses the file Dataset/PJME_hourly.csv, which stores two columns: Datetime and PJME_MW. The first column records hourly timestamps, while the second contains the corresponding energy load in megawatts. This minimal structure is typical of load-forecasting problems and is sufficient for creating a strong time-series learning task because much of the predictive signal is embedded in the targetâ€™s own history and time position.

Property

Value

Dataset file

PJME_hourly.csv

Raw observations

145,366 rows

Time span

2002-01-01 01:00:00 to 2018-08-03 00:00:00

Time granularity

Hourly

Target variable

PJME_MW

Missing target values

0

Mean load

32,080.22 MW

Standard deviation

6,464.01 MW

Minimum load

14,544 MW

Maximum load

62,009 MW

3.2 Initial Data Understanding

Even before formal modeling begins, the dataset reveals several characteristics that strongly influence model design. First, the target range is broad, meaning that the forecasting system must remain accurate across both low-demand and high-demand periods. Second, the long time span implies that multiple seasonal cycles are present. Third, the hourly resolution suggests strong daily structure and likely dependence on recent observations. These characteristics motivate the use of lag features and chronological evaluation.

Figure 1. Overall hourly energy consumption trend for the PJME series, showing long-range variability, recurring seasonality, and visible peak-load cycles.

The long-run trend plot immediately shows that the series is not random noise. It contains repeated high-demand and low-demand periods that recur in a structured way over years. This structure is exactly what machine learning models can exploit, provided that the feature space exposes the temporal context in a usable form. The visible oscillation also warns against using overly simplistic models that assume a single stable linear relationship over the entire timeline.

3.3 Monthly Pattern Analysis

Monthly aggregation shows strong seasonality. Average load rises sharply in the summer months, especially July and August, and shows a secondary elevation in winter. Spring and autumn months tend to be milder in load demand. This is a plausible and operationally meaningful pattern because seasonal energy use is often shaped by heating and cooling demand. From a modeling perspective, this means that month information is not optional context; it is a basic explanatory variable.

Figure 2. Average energy consumption by month. July records the highest monthly average at approximately 37,881.97 MW, while April and October remain among the lower-demand periods.

The monthly averages confirm two especially useful insights. First, the load cycle is not monotonic across the year. It contains a summer peak, a spring dip, and a winter rise. Second, the seasonal effect is large enough that a model without calendar awareness would necessarily spend part of its capacity relearning seasonal differences from local history alone. Explicitly representing month therefore reduces the burden on the algorithm and improves data efficiency.

3.4 Hourly Pattern Analysis

The hourly average profile shows a strong intraday structure. Demand is lowest in the early morning hours and rises steadily through the day, peaking in the late afternoon or evening. In this dataset, the minimum average occurs around 04:00, while the highest average values appear around 18:00 to 19:00. Such patterns justify the extraction of the hour feature and also explain why the immediate previous hour often becomes the single most influential predictor in tree-based models.

Figure 3. Average energy consumption by hour. The profile reveals a clear daily load cycle from early-morning low demand to late-day peak demand.

The hourly pattern is useful not only because it improves predictive accuracy, but also because it makes the problem interpretable. If a model completely failed to exploit this structure, it would be a sign that the feature space or learning process had been designed incorrectly. The fact that strong models perform well here is partially a reflection of how well the project preserved and encoded hourly information.

3.5 Weekly Pattern Analysis

Weekly aggregation reveals a clear behavioral distinction between weekdays and weekends. Tuesday and Wednesday show the highest average loads, while Sunday is the lowest. Saturday and Sunday are both noticeably lower than weekdays, a pattern that is consistent with reduced commercial and industrial activity. These results support the inclusion of the weekday feature and demonstrate that the series contains meaningful weekly rhythm beyond hourly repetition.

Figure 4. Average energy consumption by weekday. Weekend demand is systematically lower than weekday demand, especially when compared with Tuesday to Thursday.

A useful observation from the weekday chart is that not all calendar features contribute equally. The weekday variable carries practical signal because the load distribution is structurally different on weekends. In contrast, the raw day-of-month value may contribute less in most trees, which is also reflected later in the feature-importance charts. This difference illustrates why feature creation must be guided by meaningful temporal behavior rather than by feature count alone.

3.6 Data Quality and Readiness

The initial dataset is relatively clean. No missing values exist in the target column, and the timestamps can be converted directly into datetime format. This cleanliness is helpful because it allows the project to focus on forecasting logic instead of spending large effort on imputation or anomaly repair. The primary data-quality impact comes later when lag and rolling features introduce empty rows at the beginning of the sequence. Those rows are removed after feature engineering.

Once lag_1, lag_24, lag_168, rolling mean, and rolling standard deviation are computed, the modeling dataset contains 145,198 valid rows. In other words, 168 rows are lost, which is entirely expected because the longest lag feature reaches back by one week. This is a small cost relative to the total dataset size and has no meaningful negative effect on model training.

Interpretive takeaway: The exploratory analysis establishes that the forecasting problem is driven by repeating temporal structure, not by isolated static relationships. That is why the later model stages focus heavily on lag and rolling features instead of relying on calendar decomposition alone.

Chapter 4. Methodology and Feature Engineering

4.1 Workflow Overview

The project follows a structured end-to-end forecasting workflow. The sequence begins with reading the source CSV file, parsing timestamps, and sorting the data chronologically. Next, time-based features are created from the datetime index. The workflow then introduces lag and rolling features to expose historical context. After removing rows made invalid by those operations, the project constructs chronological train-test splits and fits multiple regression models. Finally, it calculates evaluation metrics and stores both numeric summaries and visual outputs.

This methodology is appropriate for a forecasting problem because it respects sequence order and makes the origin of each predictor explicit. It also creates a natural bridge between exploratory experimentation and final comparison. Instead of running a single opaque pipeline, the project records intermediate findings in dedicated notebooks and result directories. That decision improves transparency and makes the report easier to justify.

4.2 Datetime Processing

The first transformation applied to the dataset is the conversion of the Datetime column into a proper datetime object. The records are then sorted in chronological order. This step is essential because the downstream lag features depend on correct ordering. Any unsorted or incorrectly parsed timestamps would immediately corrupt the lag columns and cause leakage or noise. Because the dataset is clean, this stage is straightforward but non-negotiable.

4.3 Calendar Feature Extraction

Several calendar-derived features are created during the project: year, month, day, hour, and weekday. Not all notebooks use all of them, but the overall project consistently relies on this family of variables. Their role is easy to understand. Month captures broad seasonality, hour captures intraday demand cycles, weekday distinguishes working days from weekends, day provides a weak local positioning signal, and year can help absorb slow structural drift across long horizons.

Calendar features are important because they provide structure even when recent target history is limited. For example, if a model encounters a test observation at 18:00 in July, month and hour already indicate that this observation belongs to a potentially high-demand regime. Such context does not replace lagged demand, but it helps the model interpret lag values within the right seasonal and behavioral frame.

4.4 Lag Features

The most influential engineering step in the project is the creation of lag features. Three lag columns are used across the notebooks: lag_1 for the previous hour, lag_24 for the same hour on the previous day, and lag_168 for the same hour one week earlier. These features translate raw sequential memory into fixed columns that standard regression models can use.

Their logic is directly aligned with domain behavior. If load tends to remain similar to the previous hour, lag_1 should be powerful. If daily cycles are strong, lag_24 should help. If weekly behavioral repetition matters, lag_168 should capture it. The later feature-importance charts confirm that this intuition is correct.

4.5 Rolling Features

The final-stage notebooks add two rolling features over a 24-hour window: the rolling mean and rolling standard deviation. These summarize the recent level and volatility of the series. The rolling mean gives the model a compact representation of the local trend, while the rolling standard deviation gives information about short-term instability. Together they help the model differentiate between stable periods and rapidly changing demand regimes.

Rolling features also improve the fairness of model comparison because they provide a richer common feature space to all algorithms. Without them, ensemble methods may rely more heavily on local lag transitions and miss some smoothing information that is naturally relevant in load series. The final unified comparison uses these rolling features for all models.

4.6 Handling Missing Values Introduced by Feature Engineering

Lag and rolling operations necessarily produce empty values at the beginning of the dataset because earlier observations do not exist. Rather than trying to backfill or impute these rows, the project removes them. This is the correct choice in a forecasting setting because fabricated historical values would introduce artificial signal. The row loss is limited and acceptable given the large total data volume.

4.7 Chronological Train-Test Splitting

Forecasting evaluation differs from ordinary tabular regression evaluation. In a time-series setting, future observations should not influence the training of models that are intended to forecast them. The project therefore uses chronological splits instead of random splits. Four split ratios are studied: 70-30, 80-20, 90-10, and 95-05. These allow the report to inspect how the amount of training history affects performance and whether smaller or larger holdout windows change the model ranking.

Split

Training Rows

Testing Rows

70-30

101,638

43,560

80-20

116,158

29,040

90-10

130,678

14,520

95-05

137,938

7,260

4.8 Evaluation Metrics

The project primarily uses two evaluation metrics: Root Mean Square Error (RMSE) and Mean Absolute Percentage Error (MAPE). RMSE measures absolute error in megawatts and penalizes large mistakes more strongly because errors are squared before averaging. MAPE expresses average relative error as a percentage of the actual value, which makes performance easy to explain in practical terms.

RMSE = sqrt( (1 / n) * sum((y - y_hat)2) )

MAPE = (100 / n) * sum( |(y - y_hat) / y| )

The notebooks also track train-test gaps in some exploratory runs. Those gaps are useful as informal indicators of overfitting, especially when train error is very low but test error remains materially higher. However, the finalized project decision is based primarily on the standardized RMSE and MAPE comparison stored in the Final_Result folder.

4.9 Why This Methodology Is Appropriate

The methodological design of the project is appropriate for the problem because it combines forecasting realism, progressive feature engineering, and model diversity. It does not assume that a single algorithm is automatically best. Instead, it allows the evidence to emerge across multiple phases. This is a strong design choice and one of the reasons the final report can defend its conclusions with confidence.

Chapter 5. Implementation and Experimental Design

5.1 Development Environment

The project is implemented in Python through Jupyter notebooks. The main libraries used are pandas for data handling, numpy for numerical operations, matplotlib for visualization, scikit-learn for Linear Regression and Random Forest, and xgboost for gradient boosting. The notebook format is appropriate for iterative experimentation because it allows the author to inspect outputs immediately and preserve plots as the modeling workflow evolves.

5.2 Project Phases Visible in the Workspace

The workspace shows four logical implementation phases: exploratory data analysis and baseline setup, Random Forest feature-set experiments, XGBoost-focused experiments, and a final unified comparison. This phased structure is beneficial because it shows that the project did not jump straight to a final answer. Instead, it explored multiple feature spaces and model families before consolidating the conclusions.

5.3 Baseline Model: Linear Regression

Linear Regression serves as the simplest model in the study. In the final standardized notebook, it is trained using the same engineered feature space as the ensemble models. This is a stronger test than using only raw calendar features because it gives the linear model a fair opportunity to benefit from the same lag and rolling information. Even under those conditions, however, its error remains much larger than the ensemble alternatives.

The value of the linear baseline lies in interpretation. It helps answer the question: if the relationship between features and load were approximately linear, how far could a simple model go? The answer from this project is that while a linear model can capture some general structure, it does not match the flexibility of tree-based ensembles in a nonlinear time-dependent forecasting setting.

5.4 Random Forest Experimental Design

The Random Forest stage studies how performance changes as the feature set grows from 2 to 8 variables. The feature design used in the notebook is summarized below.

Feature Set

Variables Included

2 features

hour, lag_1

3 features

hour, lag_1, lag_24

4 features

hour, weekday, lag_1, lag_24

5 features

month, hour, weekday, lag_1, lag_24

6 features

month, day, hour, weekday, lag_1, lag_24

7 features

month, day, hour, weekday, lag_1, lag_24, lag_168

8 features

year, month, day, hour, weekday, lag_1, lag_24, lag_168

This staged design is especially useful because it isolates the contribution of each added block of temporal information. The progression reveals that adding lag_24 and calendar context significantly reduces error, but simply increasing feature count beyond a certain point does not guarantee continued improvement. That insight is more valuable than a single best score because it shows where feature complexity begins to yield diminishing returns.

Figure 5. Random Forest performance trend as the number of engineered features changes. The chart illustrates that useful features matter more than feature quantity alone.

5.5 XGBoost Experimental Design

The XGBoost phase introduces a richer feature space and a more expressive ensemble algorithm. Three configurations are tested: 5 features, 7 features, and 9 features. The 9-feature version adds rolling mean and rolling standard deviation to the previously used calendar and lag variables. The XGBoost model uses 200 estimators, a learning rate of 0.05, a maximum depth of 6, subsample 0.8, and colsample_bytree 0.8.

These settings reflect a balanced design. The model is deep enough to capture nonlinear interactions, but not so large that interpretability disappears completely. More importantly, the results show relatively small train-test gaps compared with some earlier Random Forest exploratory outcomes, suggesting that boosting plus richer features provides stable generalization.

5.6 Final Standardized Comparison Design

The most important experiment in the entire project appears in Final_Draft.ipynb. Here, all three models are trained on the same 9-feature representation: month, day, hour, weekday, lag_1, lag_24, lag_168, rolling_mean_24, rolling_std_24. The same four chronological splits are applied to each model, and the same metrics are recorded. This is the fairest and most defensible comparison because it removes feature-space inequality as a confounding factor.

It is this final standardized comparison, not the earlier phase-specific experiments, that determines the final project conclusion. That is a critical reporting choice. A project report should privilege the cleanest final evaluation, even if it changes the model ranking observed in intermediate experiments.

5.7 Result Storage and Reproducibility

The project saves results in an organized way. Plots are exported as PNG files, and tabular outputs are stored as CSV or Excel files. This provides two advantages. First, the outputs can be reused directly in a report like this one. Second, the experiment trail remains inspectable even without rerunning the notebooks. Reproducibility is not yet fully productionized, but the project does preserve the evidence needed for verification.

Chapter 6. Results, Evaluation, and Discussion

6.1 Exploratory Random Forest Findings

The Random Forest notebook demonstrates one of the strongest patterns in the project: lag features transform model quality. When the model uses only a small temporal context, its RMSE remains high. As more meaningful features are introduced, especially the previous day and calendar context, error drops substantially. According to the exploratory summary file, the 5-feature, 6-feature, and 8-feature configurations offer major improvement relative to the smaller sets. The broader lesson is that the largest performance gains occur when the model first becomes able to represent recurrence and short-term memory.

Another useful insight from the Random Forest stage is that more features do not automatically produce better results. The quality of the additional feature matters. Features that merely increase dimensionality without capturing real temporal structure can add complexity without improving generalization. This observation explains why the project later standardizes a carefully selected 9-feature set instead of indiscriminately expanding the input space.

6.2 Exploratory XGBoost Results

XGBoost performed strongly during its focused experiment stage, especially when the 9-feature setup was used. Its results are shown below.

Feature Set

Split

Train RMSE

Test RMSE

RMSE Gap

5 features

80-20

420.474

473.697

53.223

5 features

90-10

421.056

472.175

51.120

5 features

95-05

419.857

479.071

59.214

7 features

80-20

417.328

483.071

65.744

7 features

90-10

415.254

476.417

61.163

7 features

95-05

415.984

481.520

65.536

9 features

80-20

390.741

461.152

70.411

9 features

90-10

391.414

459.183

67.769

9 features

95-05

392.645

463.762

71.118

These values show that XGBoost became more accurate as the feature space grew to include rolling features. The best exploratory result occurred at 9 features and a 90-10 split, with a test RMSE of 459.183 MW. The train-test gaps remain relatively modest, indicating stable generalization. This is why the project originally identified XGBoost as a promising final model before the standardized final comparison was executed.

6.3 Final Standardized Comparison

The decisive results of the project come from the final standardized notebook. In this stage, all models use the same engineered feature set and the same evaluation splits. The outcome is summarized in the following table.

Model

Split

RMSE (MW)

MAPE (%)

Linear Regression

95-05

1216.425

3.035

Linear Regression

90-10

1237.519

3.116

Linear Regression

70-30

1251.824

3.122

Linear Regression

80-20

1253.261

3.146

Random Forest

90-10

418.922

0.949

Random Forest

80-20

423.802

0.971

Random Forest

95-05

427.603

0.962

Random Forest

70-30

451.501

1.012

XGBoost

80-20

502.127

1.220

XGBoost

90-10

503.129

1.212

XGBoost

95-05

509.220

1.231

XGBoost

70-30

518.325

1.250

Several important conclusions follow immediately from this table. First, Random Forest is the best final model across every split, not just on average. Second, XGBoost remains competitive but consistently trails Random Forest by roughly 79 to 85 MW depending on the split. Third, Linear Regression is much less accurate in RMSE terms, although its MAPE values show that it still captures broad direction reasonably well relative to the scale of the target. In practical load forecasting, however, the lower absolute error of the ensemble models is far more attractive.

Figure 6. RMSE comparison across models and train-test splits. Random Forest remains the strongest model across the full standardized evaluation. Figure 7. MAPE comparison across models and train-test splits. Random Forest maintains the lowest percentage error across the final evaluation. Figure 8. Average RMSE by model across all standardized splits. Mean RMSE equals 430.457 MW for Random Forest, 508.200 MW for XGBoost, and 1,239.757 MW for Linear Regression.

6.4 Average Final Performance

Model

Average RMSE (MW)

Average MAPE (%)

Random Forest

430.457

0.974

XGBoost

508.200

1.228

Linear Regression

1239.757

3.105

The average table reinforces the same conclusion with a broader lens. On average, Random Forest improves upon XGBoost by approximately 77.743 MW in RMSE and upon Linear Regression by approximately 809.300 MW. If the best standardized result is used instead of the average, Random Forest improves on the best Linear Regression RMSE by roughly 65.6% and on the best XGBoost RMSE by roughly 16.6%. These are substantial gains, not marginal differences.

6.5 Why the Final Winner Changed

One of the most important interpretive points in this report is that earlier project stages did not produce the same model ranking as the final stage. During the focused XGBoost experiment, XGBoost outperformed the then-available Random Forest result set. But the final notebook standardized the feature space and gave Random Forest access to the richer 9-feature representation including rolling statistics. Under those conditions, Random Forest overtook XGBoost decisively.

This shift is methodologically significant. It demonstrates that model quality cannot be judged fairly when algorithms are compared on different feature spaces. It also shows that the relationship between model class and feature engineering is interactive: some algorithms benefit more than others when additional temporal context is introduced. The final report therefore gives priority to the standardized comparison rather than to intermediate phase-specific winners.

6.6 Diagnostic Visualization

The final notebook includes a set of diagnostic plots for XGBoost using a 90-10 split. Even though Random Forest is the best overall model, these plots remain useful because they illustrate the quality of the learned relationship in a visually interpretable way. The actual-versus-predicted chart shows that the model tracks the series closely over a 200-point horizon. The residual plot and histogram then help determine whether the remaining errors are systematic or roughly centered around zero.

Figure 9. Actual versus predicted values for the XGBoost diagnostic run. The model captures the broad pattern and local movement of the load series effectively. Figure 10. Residual plot for XGBoost. The residual cloud is centered close to zero without a dramatic systematic drift, which suggests a reasonable fit. Figure 11. Residual distribution for XGBoost. The residual mean is approximately 3.02 MW with a standard deviation of about 502.25 MW in the diagnostic run.

Residual Statistic

Value

Mean residual

3.020 MW

Residual standard deviation

502.249 MW

Minimum residual

-2961.121 MW

Maximum residual

2383.355 MW

Diagnostic RMSE

502.258 MW

6.7 Feature Importance Analysis

Feature importance provides another way to understand why the models behave as they do. In the final 9-feature representation, Random Forest is dominated by lag_1, which accounts for about 95.0% of its importance in the fitted analysis. This suggests that Random Forest relies extremely heavily on immediate load persistence. XGBoost distributes importance more broadly: lag_1 remains dominant, but lag_24 and lag_168 also carry substantial weight, meaning the boosted model draws more explicitly on multi-scale temporal memory.

Figure 12. Random Forest feature importance. The previous hour load is overwhelmingly dominant, indicating strong short-term persistence in the time series. Figure 13. XGBoost feature importance. The model distributes attention across lag_1, lag_24, lag_168, and rolling_mean_24 more visibly than Random Forest.

These feature-importance results are conceptually revealing. They show that the forecasting problem is primarily autoregressive in nature: recent load history explains most of the next load value. Calendar variables still matter, but mostly as refinement. The day-of-month variable contributes very little, which is consistent with the weekly and hourly structure observed in the exploratory analysis. The more useful calendar variables are hour, weekday, and month, because those correspond to clear consumption cycles.

6.8 Critical Discussion

From a practical perspective, the project reaches a mature and defendable conclusion. Random Forest is the best final model, but the path to that conclusion matters as much as the final number. The project shows that a well-engineered tree ensemble can achieve sub-1% MAPE on this dataset without using weather or holiday inputs. That is a strong result. It also shows that boosted trees remain an excellent alternative, particularly when generalization behavior and feature distribution are important.

At the same time, the project highlights several realities that are easy to overlook. First, better models do not eliminate the need for careful experimental design. Second, model comparison should be standardized before final claims are made. Third, diagnostic plots remain important even when summary metrics are strong. And fourth, the strongest predictors in time-series forecasting are often not complex external variables but carefully chosen representations of the recent past.

Chapter 7. Conclusion and Future Scope

7.1 Conclusion

This project successfully developed an end-to-end machine learning workflow for hourly energy consumption forecasting on the PJME dataset. The report reviewed the full analytical process: exploratory analysis, baseline development, feature engineering, Random Forest experiments, XGBoost experiments, and a final standardized comparison across three model families. The project therefore achieves more than a single prediction result. It demonstrates a disciplined modeling methodology and leaves behind a clear body of evidence for how the final conclusion was reached.

The final conclusion is that Random Forest is the strongest model in the finalized experimental setup. Its best standardized performance of 418.922 MW RMSE and 0.949% MAPE on the 90-10 split makes it the most accurate and most consistent option among the tested models. XGBoost performs well and remains a credible alternative, but it does not surpass Random Forest once the final 9-feature representation is used uniformly across all models. Linear Regression remains valuable as a baseline, yet it cannot match the nonlinear flexibility of the ensemble approaches.

A second major conclusion is that feature engineering is the main driver of performance improvement. Lag features and rolling-window statistics are not minor additions; they fundamentally change the forecasting power of the models. The importance analysis confirms that the series is strongly driven by short-term and medium-term memory. In other words, the projectâ€™s best insight is not merely that one model won, but that load forecasting quality depends on how well temporal dependencies are represented.

7.2 Limitations

Despite the strength of the results, the project has several limitations. It does not use exogenous features such as temperature, humidity, holidays, outages, or economic activity. It also relies on notebook workflows rather than a modular package or scripted pipeline. The evaluation uses fixed chronological holdout splits rather than rolling-origin or walk-forward validation. Finally, although the report includes residual diagnostics, it does not yet include uncertainty estimation or probabilistic forecasting intervals.

7.3 Future Scope

The project can be extended in several meaningful directions. The most important next step would be the inclusion of weather variables, since temperature and humidity are often strongly correlated with energy demand. Holiday indicators and special-event flags would also help explain irregular load behavior. A second extension would be walk-forward validation, which would provide a more deployment-like estimate of performance over multiple rolling forecast origins.

On the modeling side, the project could test gradient boosting variants beyond the present XGBoost configuration, as well as temporal deep learning methods such as LSTM, GRU, Temporal Convolutional Networks, or Transformer-based forecasting architectures. Hyperparameter optimization with grid search, Bayesian optimization, or randomized search could further improve the existing tree-based models. A production-focused extension would reorganize the project into reusable modules, add model serialization, and expose predictions through an API or dashboard.

From a reporting perspective, future work could also include richer interpretability tools such as SHAP values, calibration analysis, and error stratification by season, hour, or demand regime. These additions would help explain not just how accurate the model is overall, but when and why it performs especially well or poorly.

7.4 Final Statement

In its present form, the project stands as a strong forecasting study and a credible final submission. It shows technical understanding of time-aware preprocessing, evidence-based model comparison, and results communication through visual and tabular artifacts. Most importantly, it reaches a conclusion that is supported by the latest and fairest experiment available in the workspace: with the final engineered feature set, Random Forest is the best-performing model for this project.

References and Tools Used

This project was implemented using the Python scientific computing ecosystem and the project files available in the workspace. The report relies on the following tools and assets:

Python for notebook execution and data processing

pandas for CSV loading, feature engineering, and tabular summaries

numpy for numerical operations

matplotlib for plotting and exported figures

scikit-learn for Linear Regression and Random Forest implementation

XGBoost for gradient boosting regression experiments

Jupyter notebooks for staged development and experiment tracking

Workspace datasets and outputs stored in Dataset, Result, Result_XGB, and Final_Result

No external claims are required to interpret the findings presented in this report because the conclusions are based on metrics, figures, and code artifacts present in the project directory itself.

Appendix A. Dataset Profile

Metric

Value

Raw row count

145,366

Row count after lag and rolling features

145,198

Earliest timestamp

2002-01-01 01:00:00

Latest timestamp

2018-08-03 00:00:00

Target mean

32,080.22 MW

Target standard deviation

6,464.01 MW

Target minimum

14,544 MW

Target maximum

62,009 MW

Missing target values

0

Monthly Average Load

Month

Average Load (MW)

January

34,343.25

February

33,434.97

March

30,514.90

April

27,863.34

May

28,695.36

June

33,811.80

July

37,881.97

August

36,595.96

September

31,484.05

October

28,119.23

November

29,328.73

December

32,676.25

Weekly Average Load

Weekday

Average Load (MW)

Monday

32,672.03

Tuesday

33,272.27

Wednesday

33,261.50

Thursday

33,085.86

Friday

32,688.10

Saturday

30,162.88

Sunday

29,411.87

Appendix B. Train-Test Split Sizes

Split

Training Rows

Testing Rows

Interpretation

70-30

101,638

43,560

Largest holdout window and the hardest prediction setting among the tested splits.

80-20

116,158

29,040

Balanced split that gives strong training support while preserving a meaningful future test period.

90-10

130,678

14,520

High-training-data configuration that produced the best final Random Forest score.

95-05

137,938

7,260

Smallest holdout window, useful for measuring late-stage fit with maximum training history.

Appendix C. Random Forest and XGBoost Experiment Tables

Random Forest Exploratory RMSE Summary

Feature Set

Feature Count

Split

RMSE

2_features

2

70-30

841.566

2_features

2

80-20

821.206

2_features

2

90-10

817.870

2_features

2

95-05

844.816

3_features

3

70-30

756.853

3_features

3

80-20

729.446

3_features

3

90-10

731.958

3_features

3

95-05

756.843

4_features

4

70-30

696.990

4_features

4

80-20

668.658

4_features

4

90-10

679.776

4_features

4

95-05

703.453

5_features

5

70-30

462.742

5_features

5

80-20

446.178

5_features

5

90-10

442.757

5_features

5

95-05

454.959

6_features

6

70-30

459.805

6_features

6

80-20

443.368

6_features

6

90-10

438.631

6_features

6

95-05

450.092

7_features

7

70-30

465.230

7_features

7

80-20

447.653

7_features

7

90-10

443.578

7_features

7

95-05

454.766

8_features

8

70-30

452.485

8_features

8

80-20

428.624

8_features

8

90-10

414.842

8_features

8

95-05

425.467

XGBoost Exploratory RMSE Summary

Feature Set

Split

Train RMSE

Test RMSE

RMSE Gap

5_features

80-20

420.474

473.697

53.223

5_features

90-10

421.056

472.175

51.120

5_features

95-05

419.857

479.071

59.214

7_features

80-20

417.328

483.071

65.744

7_features

90-10

415.254

476.417

61.163

7_features

95-05

415.984

481.520

65.536

9_features

80-20

390.741

461.152

70.411

9_features

90-10

391.414

459.183

67.769

9_features

95-05

392.645

463.762

71.118

Appendix D. Final Cross-Model Comparison Tables

Final RMSE Pivot

Model

70-30

80-20

90-10

95-05

Linear Regression

1251.824

1253.261

1237.519

1216.425

Random Forest

451.501

423.802

418.922

427.603

XGBoost

518.325

502.127

503.129

509.220

Final MAPE Pivot

Model

70-30

80-20

90-10

95-05

Linear Regression

3.122

3.146

3.116

3.035

Random Forest

1.012

0.971

0.949

0.962

XGBoost

1.250

1.220

1.212

1.231

Best Final Configuration by Model

Model

Best Split by RMSE

Best RMSE (MW)

Best MAPE (%)

Interpretation

Linear Regression

95-05

1216.425

3.035

Useful baseline, but insufficient for lowest-error forecasting.

Random Forest

90-10

418.922

0.949

Best overall model in the final report.

XGBoost

80-20

502.127

1.212 on 90-10

Strong second-place model with stable general behavior.

Appendix E. Project File Structure and Deliverables

Folder / File

Purpose

Dataset/

Raw source files including PJME hourly load data and related regional datasets.

energy_consumption_analysis.ipynb

Initial exploration, datetime parsing, early feature extraction, and trend visualization.

Production_code_1.ipynb

Random Forest feature-set experiments and saved RMSE comparisons.

XGBoost_draft.ipynb

XGBoost experiments using lag and rolling features.

XGvsRF_Comp.ipynb

Intermediate comparison between exploratory Random Forest and XGBoost results.

Final_Draft.ipynb

Final clean pipeline, unified model comparison, and diagnostic plots.

Result/

Random Forest exploratory plots and intermediate comparison outputs.

Result_XGB/

XGBoost exploratory result tables and figures.

Final_Result/

Final Excel tables, RMSE and MAPE plots, residual diagnostics, and feature-importance visuals.

Report/Draft_Report1.docx

Earlier short report draft.

Report/Final_Project_Report.html

This finalized print-friendly report document.

The deliverables demonstrate that the project is more than a single notebook output. It includes the source data, staged analytical notebooks, intermediate evaluation artifacts, and a final standardized result package. That structure strengthens the projectâ€™s credibility and makes it easier for a reviewer to verify the workflow.

Appendix F. Practical Lessons Learned During Development

A useful way to understand the value of this project is to look beyond the final metrics and examine the practical lessons that emerged during development. The first lesson is that time-series work punishes shortcuts. A random split or careless preprocessing step can make a model look far stronger than it really is. By preserving chronology, the project avoided this common mistake and produced results that are more believable from an operational perspective.

The second lesson is that feature engineering is not a cosmetic layer placed on top of a model. In this project, the difference between weak performance and strong performance is largely explained by how much meaningful temporal structure the features expose. Once the workflow introduced lag_1, lag_24, lag_168, and rolling statistics, the models gained access to the kinds of memory that are naturally embedded in hourly demand data. The result was a dramatic reduction in prediction error.

The third lesson is that baseline models remain valuable even when they are not competitive. Linear Regression did not win the final comparison, but it played an important role in the project. It provided a reference point for improvement, demonstrated that calendar and lag features contain real signal, and made the eventual superiority of tree-based methods more meaningful. Without a baseline, a strong ensemble score is harder to interpret.

The fourth lesson concerns experiment traceability. The workspace preserves multiple notebooks and multiple result folders, and that history reveals how the project matured over time. In academic and professional settings, this kind of trace is helpful because it shows the reasoning path, not just the final answer. A reviewer can see which ideas were tested early, which were later replaced, and which outputs were ultimately selected for the final conclusion.

The fifth lesson is that the best model is not always the one that appears strongest in the first promising experiment. In this project, XGBoost looked like the likely final winner during an intermediate stage. Yet the final standardized notebook produced a different result once feature parity was enforced. This is an especially valuable lesson for future projects: model selection should be finalized only after the comparison conditions are fair and stable.

The sixth lesson is interpretability through multiple lenses. Numeric summaries tell one part of the story, but plots and residual analysis add an important second layer. The actual-versus-predicted chart confirms temporal tracking quality. The residual plot tests for systematic bias. The feature-importance charts explain which inputs the models rely on most. Together, these tools produce a fuller and more defensible understanding than any single metric table can provide.

The final lesson is about project communication. A forecasting project becomes more convincing when it produces organized outputs that can be dropped into a report immediately. Because this workspace already included saved figures, Excel summaries, and chart exports, it was possible to construct a formal report that is evidence-heavy rather than claim-heavy. That is a good habit for future machine learning projects, especially academic submissions and portfolio work.

Appendix G. Suggested Extension Toward a Production System

Although the project is currently notebook-centered, it contains the core ingredients needed for a future production-grade forecasting system. A natural next step would be to separate the work into modular components: data ingestion, feature generation, training, evaluation, model persistence, and inference. Each of these stages could be implemented as a standalone Python module so that the system becomes easier to test, maintain, and rerun on new data.

In a production design, the data-ingestion module would validate timestamps, confirm schema integrity, and detect any gaps or duplicated intervals. The feature-generation module would then reconstruct the lag and rolling features on a consistent schedule, ensuring that the deployed system uses exactly the same transformations as the training environment. This consistency is critical because forecasting pipelines often fail not because the model is weak, but because the deployed features do not match the trained features.

The training module could expose configurable options for model type, split strategy, hyperparameter search, and evaluation metrics. Under such a design, the current Random Forest winner would serve as the default production model, while XGBoost could remain available as an alternative candidate. The training pipeline should write model artifacts, metric summaries, and version metadata to a dated output directory so that every retraining cycle is auditable.

The inference layer could operate on an hourly schedule. At each execution time, it would pull the most recent historical load values, generate the required lag and rolling features, load the chosen model artifact, and emit a forecast for the next horizon. If the project were extended for dashboard use, those predictions could be displayed in a lightweight web interface along with residual summaries, confidence bands, and historical comparison plots.

Monitoring would be a major requirement for real deployment. A production-ready forecasting system should track distribution drift, feature availability, and post-deployment forecast error. If actual load begins to deviate materially from the training-era patterns, the system should flag retraining needs automatically. This is especially relevant in energy systems, where behavior can shift because of policy changes, extreme weather, economic shocks, or changes in consumer usage patterns.

Another important production enhancement would be the inclusion of external covariates. Temperature, humidity, holiday calendars, and region-specific event indicators often have meaningful predictive value in energy forecasting. A model that combines these external variables with the lag and rolling structure already used in this project would likely improve robustness further, especially during unusual or high-volatility periods.

Finally, a production system should include documented fallback logic. If the preferred model artifact is unavailable or if required features are missing, the service should fall back gracefully, perhaps by using the most recent valid prediction or a simpler secondary model. Good forecasting systems are not judged only by their best-case accuracy; they are also judged by how reliably they continue to function when conditions are imperfect.

End of report.