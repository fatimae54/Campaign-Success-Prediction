"""Shared data preparation used by the training and evaluation notebooks."""
from pathlib import Path

import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "digital_marketing_campaigns_smes.csv"


def prepare_data(path=DATA_PATH):
    """Return balanced features, balanced target and the fitted preprocessor."""
    campaigns = pd.read_csv(path)
    campaigns["company_size"] = campaigns["company_size"].replace(
        {"Nov-50": "11-50", "10-Jan": "1-10"}
    )
    campaigns = campaigns.drop(columns=["campaign_id"])

    X = campaigns.drop(columns=["success"])
    y = campaigns["success"]
    word_columns = X.select_dtypes(include="object").columns
    number_columns = X.select_dtypes(exclude="object").columns

    preprocess = Pipeline([
        ("encode", ColumnTransformer([
            ("words", OneHotEncoder(handle_unknown="ignore", sparse_output=False), word_columns),
            ("numbers", "passthrough", number_columns),
        ])),
        ("scale", StandardScaler()),
    ])
    X_ready = preprocess.fit_transform(X)
    X_balanced, y_balanced = SMOTE(random_state=42).fit_resample(X_ready, y)
    return X_balanced, y_balanced, preprocess
