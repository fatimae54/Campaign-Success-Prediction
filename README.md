# Predicting the Success of Marketing Campaigns Using Machine Learning

Course: Tools and Techniques for Data Science. Instructor: Dr. Danish.
Team: Fatima Amjad (2604862) and Momina Ejaz (2604836), Air University Islamabad.

## Problem
Predict whether an SME digital marketing campaign succeeds (1) or fails (0) from its characteristics, and compare seven classification models.

## Dataset
[Digital Marketing Campaigns for SMEs](https://www.kaggle.com/datasets/farhanmittho/digital-marketing-campaigns-for-smes) by Muhammad Farhan (Kaggle): 10,000 campaigns and 19 columns, with 8,967 successes and 1,033 failures. The data is not stored here; see [data/README.md](data/README.md).

## Setup
```
python -m venv .venv
.venv\Scripts\activate        # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

## How to run
Download the CSV into `data/`, then run each notebook in `notebooks/` from top to bottom:

1. `01_eda.ipynb`: data checks and exploratory analysis
2. `02_preprocessing.ipynb`: label repair, encoding, scaling, SMOTE
3. `03_model_training.ipynb`: hyperparameter tuning with 5-fold cross-validation
4. `04_evaluation.ipynb`: confusion matrices, feature importance, ROC-AUC, results table

## Structure
| Folder | Contents |
|---|---|
| `data/` | Download instructions |
| `notebooks/` | The four notebooks above |
| `src/` | Shared data preparation |
| `figures/` | Plots used in the report and slides |
| `report/` | Research report (PDF) |
| `slides/` | Presentation (PPTX) |

## Key results (5-fold cross-validation)
| Model | Accuracy | F1 (success) | ROC-AUC |
|---|---|---|---|
| SVC | 0.957 | 0.956 | 0.993 |
| Random Forest | 0.952 | 0.954 | 0.989 |
| Gradient Boosting | 0.941 | 0.944 | 0.955 |
| AdaBoost | 0.902 | 0.910 | 0.935 |
| Decision Tree | 0.872 | 0.870 | 0.872 |
| KNN | 0.823 | 0.785 | 0.918 |
| Logistic Regression | 0.549 | 0.548 | 0.569 |

## Limitation
Scaling and SMOTE were applied before cross-validation and there is no separate held-out test set, so these scores are likely optimistic.
