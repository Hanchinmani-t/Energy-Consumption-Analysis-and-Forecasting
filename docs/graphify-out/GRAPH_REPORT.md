# Graph Report - D:\Mini Project  (2026-04-23)

## Corpus Check
- 61 files · ~50,896 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 140 nodes · 399 edges · 11 communities detected
- Extraction: 96% EXTRACTED · 4% INFERRED · 0% AMBIGUOUS · INFERRED: 17 edges (avg confidence: 0.82)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- [[_COMMUNITY_Forecasting Models|Forecasting Models]]
- [[_COMMUNITY_Datasets and Load Zones|Datasets and Load Zones]]
- [[_COMMUNITY_Datasets and Load Zones 2|Datasets and Load Zones 2]]
- [[_COMMUNITY_Forecasting Models 2|Forecasting Models 2]]
- [[_COMMUNITY_Datasets and Load Zones 3|Datasets and Load Zones 3]]
- [[_COMMUNITY_Community 5|Community 5]]
- [[_COMMUNITY_Evaluation Metrics and Results|Evaluation Metrics and Results]]
- [[_COMMUNITY_Evaluation Metrics and Results 2|Evaluation Metrics and Results 2]]
- [[_COMMUNITY_Forecasting Models 3|Forecasting Models 3]]
- [[_COMMUNITY_Notebook Code Workflow|Notebook Code Workflow]]
- [[_COMMUNITY_Community 10|Community 10]]

## God Nodes (most connected - your core abstractions)
1. `Energy Consumption Forecasting Project` - 70 edges
2. `Hourly Energy Consumption Data` - 29 edges
3. `RMSE` - 26 edges
4. `Train Test Split` - 20 edges
5. `Random Forest Regressor` - 18 edges
6. `XGBoost Regressor` - 18 edges
7. `Calendar Features` - 15 edges
8. `Lag Features` - 12 edges
9. `Linear Regression` - 12 edges
10. `PJM Load Forecasting` - 11 edges

## Surprising Connections (you probably didn't know these)
- `Energy Consumption Forecasting Project` --has_component--> `Time Series Trend`  [INFERRED]
  . → Result/energy_consumption_trend.png
- `Energy Consumption Forecasting Project` --has_component--> `RMSE Gap`  [INFERRED]
  . → Result/rmse_gap.png
- `Energy Consumption Forecasting Project` --has_component--> `Generalization Gap`  [INFERRED]
  . → Result/rmse_gap.png
- `Energy Consumption Forecasting Project` --has_component--> `Model Comparison`  [INFERRED]
  . → Result_XGB/xgb_avg_rmse.png
- `Energy Consumption Forecasting Project` --has_component--> `Best Model by RMSE`  [INFERRED]
  . → graphify-out/converted/final_comparison_0c8ed303.md

## Hyperedges (group relationships)
- **Model Comparison Workflow** — Random Forest Model, XGBoost Model, Linear Regression Model, RMSE, MAPE [EXTRACTED 0.95]
- **Time Series Feature Engineering** — Lag Features, Rolling Features, Calendar Features, Hourly Energy Consumption Data [EXTRACTED 0.90]
- **Evaluation Artifact Set** — Actual vs Predicted Load, Residual Analysis, RMSE, MAPE, Feature Importance [EXTRACTED 0.90]

## Communities

### Community 0 - "Forecasting Models"
Cohesion: 0.11
Nodes (12): Best Model by RMSE, Data Ingestion, Energy Consumption Forecasting Project, Error Distribution, Forecast Accuracy, Generalization Gap, Model Comparison, Model Result Visualization (+4 more)

### Community 1 - "Datasets and Load Zones"
Cohesion: 0.07
Nodes (14): Hourly Energy Consumption Data, Load Zone: AEP, Load Zone: COMED, Load Zone: DAYTON, Load Zone: DEOK, Load Zone: DOM, Load Zone: DUQ, Load Zone: EKPC (+6 more)

### Community 2 - "Datasets and Load Zones 2"
Cohesion: 0.15
Nodes (11): Load Zone: PJME, Python library: matplotlib, Python library: matplotlib.pyplot, Python library: numpy, Python library: os, Python library: pandas, Python library: sklearn, Python library: sklearn.ensemble (+3 more)

### Community 3 - "Forecasting Models 2"
Cohesion: 0.24
Nodes (12): 70-30 Split, 80-20 Split, 90-10 Split, 95-05 Split, Linear Regression Model, Random Forest Model, Train Test Split, XGBoost 5_features (+4 more)

### Community 4 - "Datasets and Load Zones 3"
Cohesion: 0.39
Nodes (11): Actual vs Predicted Load, Calendar Features, Feature Engineering, Feature Importance, Lag Features, Linear Regression, MAPE, PJM Load Forecasting (+3 more)

### Community 5 - "Community 5"
Cohesion: 0.4
Nodes (0): 

### Community 6 - "Evaluation Metrics and Results"
Cohesion: 0.67
Nodes (0): 

### Community 7 - "Evaluation Metrics and Results 2"
Cohesion: 1.0
Nodes (0): 

### Community 8 - "Forecasting Models 3"
Cohesion: 1.0
Nodes (0): 

### Community 9 - "Notebook Code Workflow"
Cohesion: 1.0
Nodes (0): 

### Community 10 - "Community 10"
Cohesion: 1.0
Nodes (0): 

## Knowledge Gaps
- **20 isolated node(s):** `Data Ingestion`, `Model Training`, `Python library: matplotlib.pyplot`, `Python library: sklearn.ensemble`, `Python library: sklearn.linear_model` (+15 more)
  These have ≤1 connection - possible missing edges or undocumented components.
- **Thin community `Evaluation Metrics and Results 2`** (2 nodes): `Draft_1.py`, `rmse()`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Forecasting Models 3`** (2 nodes): `XGBoost_draft.py`, `rmse()`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Notebook Code Workflow`** (1 nodes): `Production_code_1.py`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Community 10`** (1 nodes): `XGvsRF_Comp.py`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Energy Consumption Forecasting Project` connect `Forecasting Models` to `Datasets and Load Zones`, `Datasets and Load Zones 2`, `Forecasting Models 2`, `Datasets and Load Zones 3`?**
  _High betweenness centrality (0.494) - this node is a cross-community bridge._
- **Why does `Hourly Energy Consumption Data` connect `Datasets and Load Zones` to `Forecasting Models`, `Datasets and Load Zones 2`, `Datasets and Load Zones 3`?**
  _High betweenness centrality (0.084) - this node is a cross-community bridge._
- **Why does `RMSE` connect `Forecasting Models` to `Datasets and Load Zones 2`, `Forecasting Models 2`, `Datasets and Load Zones 3`?**
  _High betweenness centrality (0.039) - this node is a cross-community bridge._
- **Are the 10 inferred relationships involving `Energy Consumption Forecasting Project` (e.g. with `Data Ingestion` and `Feature Engineering`) actually correct?**
  _`Energy Consumption Forecasting Project` has 10 INFERRED edges - model-reasoned connections that need verification._
- **What connects `Data Ingestion`, `Model Training`, `Python library: matplotlib.pyplot` to the rest of the system?**
  _20 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Forecasting Models` be split into smaller, more focused modules?**
  _Cohesion score 0.11 - nodes in this community are weakly interconnected._
- **Should `Datasets and Load Zones` be split into smaller, more focused modules?**
  _Cohesion score 0.07 - nodes in this community are weakly interconnected._