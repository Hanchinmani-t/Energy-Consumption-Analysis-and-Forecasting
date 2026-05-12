# Energy Consumption Forecasting

This project explores hourly energy consumption forecasting using the PJM hourly load dataset. It compares Linear Regression, Random Forest, and XGBoost models across multiple train-test splits and feature sets, then saves evaluation tables and plots for analysis.

## Project Structure

```text
Mini Project/
├── data/
│   └── raw/                  # Original CSV datasets
├── docs/
│   └── graphify-out/         # Generated graph/documentation artifacts
├── notebooks/                # Jupyter notebooks used during development
├── reports/
│   └── drafts/               # Project report drafts and DOCX files
├── results/
│   └── experiments/          # Model outputs, CSVs, Excel files, and plots
├── scripts/
│   └── final_pipeline.py     # Clean Python entry point for the final workflow
├── requirements.txt
└── .gitignore
```

## Models Used

- Linear Regression
- Random Forest Regressor
- XGBoost Regressor

## Main Dataset

The primary dataset used by the final pipeline is:

- `data/raw/PJME_hourly.csv`

Additional PJM zone datasets are also included for experimentation.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
python scripts/final_pipeline.py
```

The script writes outputs to:

- `results/experiments/Final_Result/`

## Repository Notes

- The repository includes datasets and generated result files so the project is easy to review on GitHub.
- Temporary notebook checkpoints and Office lock files are ignored through `.gitignore`.
- `docs/graphify-out/` contains generated graph-based documentation artifacts from earlier project analysis.
