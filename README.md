# Titanic Survival Prediction

Binary classification on the classic Kaggle Titanic dataset, comparing Logistic Regression, Decision Tree, and Random Forest classifiers on passenger survival.

## Project Overview

This project predicts Titanic passenger survival from demographic and ticket features (class, sex, age, fare, family size). Three classifiers are trained on the same engineered feature set and compared on accuracy, precision, recall, and F1 score.

## Problem Statement

Given a passenger's class, sex, age, fare, and family-size information, predict whether they survived. This is a standard supervised binary classification problem, useful for comparing how a linear model, a single tree, and an ensemble handle a small, mixed-type tabular dataset.

## Objectives

- Explore the dataset for missing values and survival patterns by sex, class, and other features
- Clean the data and engineer model-ready features
- Train and evaluate Logistic Regression, Decision Tree, and Random Forest classifiers
- Compare model performance and identify the strongest classifier for this dataset

## Dataset

The classic [Kaggle Titanic dataset](https://www.kaggle.com/competitions/titanic/data) (`train.csv`, 891 rows × 12 columns).

- **Target variable:** `Survived` (0 = did not survive, 1 = survived)
- **Key features:** `Pclass`, `Sex`, `Age`, `SibSp`, `Parch`, `Fare`, `Embarked`
- **Missing values (train set):** `Age` — 177 missing, `Cabin` — 687 missing, `Embarked` — 2 missing

`train.csv` / `test.csv` are the standard, freely available Kaggle competition files and are not redistributed here — see [`data/raw/README.md`](data/raw/README.md).

## Technologies & Tools

Python · pandas · NumPy · Matplotlib · Seaborn · scikit-learn (Logistic Regression, Decision Tree, Random Forest)

## Methodology

1. **EDA** — missing-value audit, survival distribution, survival by sex/class, correlation matrix
2. **Cleaning** — median-impute `Age`, mode-impute `Embarked`, drop `PassengerId`/`Name`/`Ticket`/`Cabin`
3. **Feature engineering** — one-hot encode `Sex` and `Embarked`
4. **Modeling** — 80/20 train-test split (`random_state=42`); fit Logistic Regression, Decision Tree, and Random Forest
5. **Evaluation** — accuracy, precision, recall, F1, confusion matrix, classification report; compare all three models

## Results

| Model | Accuracy |
|---|---|
| Logistic Regression | 81.0% |
| Decision Tree | 78.2% |
| **Random Forest** | **82.1%** |

Logistic Regression detail (test set, n=179): precision 78.6%, recall 74.3%, F1 76.4%.

## Key Insights

- **Random Forest was the strongest model** at 82.1% accuracy, ahead of Logistic Regression (81.0%) and the single Decision Tree (78.2%) — consistent with ensembles typically outperforming a single tree on tabular data.
- **Sex was the strongest visual predictor of survival**: the EDA charts show a large majority of women survived while a large majority of men did not, matching the historical "women and children first" evacuation pattern.
- **Passenger class also mattered**: 1st-class passengers had a visibly higher survival rate than 3rd-class passengers.
- On the held-out test set, Logistic Regression correctly classified 90/105 non-survivors and 55/74 survivors — recall (74.3%) trails precision (78.6%), meaning the model misses more true survivors than it falsely flags.

## Visualizations

**Gender vs. survival**

![Gender vs survival](images/gender_vs_survival.png)

**Passenger class vs. survival**

![Passenger class vs survival](images/pclass_vs_survival.png)

**Correlation matrix**

![Correlation matrix](images/correlation_matrix.png)

**Confusion matrix (Logistic Regression)**

![Confusion matrix](images/confusion_matrix_logreg.png)

**Model comparison**

![Model comparison](images/model_comparison.png)

## Project Structure

```text
titanic-survival-prediction/
│
├── README.md
├── titanic_survival_prediction.ipynb
├── requirements.txt
│
├── data/
│   ├── raw/
│   │   └── README.md
│   └── processed/
│
├── images/
│   ├── gender_vs_survival.png
│   ├── pclass_vs_survival.png
│   ├── correlation_matrix.png
│   ├── confusion_matrix_logreg.png
│   └── model_comparison.png
│
└── LICENSE
```

## Installation

```bash
git clone https://github.com/shanram7752/titanic-survival-prediction.git
cd titanic-survival-prediction
pip install -r requirements.txt
```

## How to Run

1. Download `train.csv` and `test.csv` from [Kaggle](https://www.kaggle.com/competitions/titanic/data) into `data/raw/` (see [`data/raw/README.md`](data/raw/README.md)).
2. Launch Jupyter and open `titanic_survival_prediction.ipynb`:
   ```bash
   jupyter notebook titanic_survival_prediction.ipynb
   ```
3. Or upload the notebook to [Google Colab](https://colab.research.google.com/) and upload the CSVs when prompted.

All charts, metrics, and the model comparison table are already saved in the notebook, so you can also just read it on GitHub without running anything.

## Future Improvements

- Engineer a `Title` feature from the `Name` field (Mr/Mrs/Miss/Master) before dropping it — titles are a known strong predictor in this dataset
- Add a `FamilySize` feature from `SibSp` + `Parch`
- Hyperparameter-tune the Random Forest with cross-validation instead of a single train/test split
- Evaluate with stratified k-fold cross-validation for a more robust accuracy estimate
- Generate predictions on `test.csv` and format a Kaggle submission file

## Author

**SHAN RAM**

GitHub: [shanram7752](https://github.com/shanram7752)

LinkedIn: `[ADD LINK]`

Portfolio: `[ADD LINK]`
