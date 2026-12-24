# KickOffProb

### Machine Learning-Based Premier League Match Outcome Prediction and Season Simulation

**Nile University — School of Information Technology and Computer Science**

Machine Learning Course | Fall 2026

**Project Status:** Phase 2 — Preliminary Submission

---

## 1. Project Overview

KickOffProb is a machine learning project designed to predict English Premier League match outcomes using historical football data and engineered pre-match features.

The project investigates different machine learning algorithms through a standardized experimental framework to identify effective approaches for predicting football match outcomes.

An additional extension aims to predict match scores and simulate complete Premier League seasons, including league standings and champion prediction.

## 2. Project Objectives

- Predict home wins, draws, and away wins.
- Compare multiple machine learning algorithms.
- Apply chronological cross-validation.
- Prevent data leakage during preprocessing and training.
- Evaluate models using consistent performance metrics.
- Investigate class imbalance and prediction errors.
- Compare computational efficiency.
- Simulate Premier League season standings.

## 3. Dataset

The dataset contains historical English Premier League matches covering the 2000/2001 through 2025/2026 seasons.

| Dataset Property | Value |
|---|---:|
| Total matches | 9,880 |
| Input features | 46 |
| Target classes | 3 |
| Training matches | 6,840 |
| Validation matches | 1,520 |
| Testing matches | 1,520 |
| Cross-validation folds | 5 |
| Random state | 42 |

### Target Classes

| Label | Description |
|---|---|
| H | Home Win |
| D | Draw |
| A | Away Win |

### Feature Categories

- Historical Elo ratings
- Recent team form
- Previous match performance
- Goals scored and conceded
- Historical shooting statistics
- Points per game
- Home and away performance
- Rest days
- Head-to-head performance
- Team performance differences

Only information intended to be available before each match is used as model input.

## 4. Machine Learning Models

### Engine 1 — Match Outcome Classification

| Model | Role | Status |
|---|---|---|
| Dummy Classifier | Majority-class baseline | Completed |
| Logistic Regression | Simple baseline | Completed |
| Ordinal Linear Regression | Candidate model | Completed |
| Decision Tree | Candidate model | Pending integration |
| K-Nearest Neighbors | Candidate model | Pending integration |
| Support Vector Machine | Candidate model | Pending integration |
| Gradient Boosting | Candidate model | Pending integration |

### Engine 2 — Goals Prediction and Season Simulation

| Component | Status |
|---|---|
| Home Goals Poisson Regression | Pending integration |
| Away Goals Poisson Regression | Pending integration |
| Match Score Simulation | Pending integration |
| Season Standings Simulation | Pending integration |
| Champion Prediction | Pending integration |

## 5. Experimental Methodology

The project follows a standardized machine learning workflow:

1. Historical data collection.
2. Data cleaning and feature engineering.
3. Chronological dataset splitting.
4. Training-only preprocessing.
5. Baseline model development.
6. Candidate model development.
7. Hyperparameter optimization.
8. Five-fold chronological cross-validation.
9. Validation performance comparison.
10. Final model selection.
11. Held-out test evaluation.
12. Season simulation.

Median imputation and feature scaling, where required, are performed inside model pipelines to prevent preprocessing leakage between training and evaluation datasets.

## 6. Evaluation Metrics

Macro F1-score is the primary model selection metric because it gives equal importance to all three outcome classes.

Additional evaluation metrics include:

- Accuracy
- Balanced Accuracy
- Macro Precision
- Macro Recall
- Weighted F1-score
- Per-class F1-score
- Confusion Matrix
- Log Loss, where applicable
- Multiclass Brier Score, where applicable
- Training Time
- Inference Time
- Model Size

## 7. Preliminary Experimental Results

The following results were obtained using the validation dataset.

| Model | Accuracy | Balanced Accuracy | Macro F1 |
|---|---:|---:|---:|
| Dummy Classifier | 43.42% | 33.33% | 0.2018 |
| Logistic Regression | 51.97% | 47.21% | 0.4653 |
| Ordinal Linear Regression | 50.53% | 48.32% | 0.4838 |

Ordinal Linear Regression currently achieves the highest Macro F1-score among the completed models, while Logistic Regression achieves the highest validation accuracy.

These results are preliminary. Final model selection and held-out test evaluation have not yet been performed.

## 8. Project Structure

```text
KickOffProb/
├── data/
│   ├── prepared/
│   ├── splitted/
│   ├── split_indices/
│   │   └── cv/
│   ├── cleaned_matches.xlsx
│   ├── raw_matches.xlsx.csv
│   └── preprocess_matches.ipynb
├── docs/
├── models/
├── notebooks/
│   ├── models.ipynb
│   └── benchmark.ipynb
├── results/
│   ├── dummy/
│   ├── logistic_regression/
│   ├── ordinal_linear/
│   └── figures/
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── evaluation.py
│   ├── training.py
│   └── ordinal_linear.py
├── tests/
├── eda.ipynb
├── EPL_Data_Card_Final.pdf
├── quality_checklist.md
├── report.pdf
├── requirements.txt
├── requirements-lock.txt
├── .gitignore
└── README.md
```

## 9. Technologies

- Python 3.13.1
- NumPy
- Pandas
- Scikit-learn
- SciPy
- Matplotlib
- Seaborn
- Joblib
- Jupyter Notebook
- Visual Studio Code
- Git and GitHub

## 10. Installation and Setup

### Clone the Repository

```bash
git clone https://github.com/OmarNabil445/KickOffProb.git
cd KickOffProb
```

Repository access is required because the repository is private.

### Create a Virtual Environment

```powershell
python -m venv .venv
```

### Activate the Virtual Environment on Windows

```powershell
.\.venv\Scripts\Activate.ps1
```

### Install Dependencies

```powershell
python -m pip install -r requirements-lock.txt
```

### Register the Jupyter Kernel

```powershell
python -m ipykernel install --user --name kickoffprob --display-name "Python (KickOffProb)"
```

## 11. Running the Project

Open the project in Visual Studio Code.

```powershell
code .
```

### Verify the Shared Framework

```powershell
python -m src.config
python -m src.data_loader
python -m src.preprocessing
python -m src.evaluation
python -m src.training
python -m src.ordinal_linear
```

### Execute the Notebooks

Run the following notebooks in order:

1. `notebooks/models.ipynb`
2. `notebooks/benchmark.ipynb`

Select the project virtual environment as the notebook kernel and execute all cells from top to bottom.

The trained models, evaluation results, CSV logs, and figures are saved in their corresponding project directories.

## 12. Reproducibility

The project uses the following practices to support reproducible experiments:

- Fixed random state of 42 where applicable.
- Saved chronological dataset splits.
- Saved cross-validation indices.
- Consistent preprocessing pipelines.
- Standardized evaluation metrics.
- Saved hyperparameter search results.
- Saved trained models.
- Version-pinned dependencies.
- Saved notebook outputs.

## 13. Remaining Work

The final project version will include:

- Integration of the remaining candidate models.
- Feature importance analysis.
- Learning curve analysis.
- Probability calibration analysis.
- Feature ablation experiments.
- Statistical significance testing.
- Detailed misclassification analysis.
- Final computational efficiency comparison.
- Held-out test evaluation.
- Poisson-based goals prediction.
- Premier League season simulation.
- Final IEEE-format research paper.

## 14. Data Source

Historical English Premier League match data is sourced from Football-Data.co.uk.

https://www.football-data.co.uk/

Additional dataset documentation and feature descriptions are provided in the project data card and Phase 1 documentation.

## 15. Submission Status

This repository currently represents the preliminary Phase 2 submission of KickOffProb.

The completed experiments establish the shared machine learning framework, baseline models, initial candidate model, and preliminary benchmarking system.

Remaining team contributions and advanced experiments will be integrated into the final submission.

---

**KickOffProb — Premier League Match Outcome Prediction and Season Simulation**

Developed as an academic machine learning project at Nile University.