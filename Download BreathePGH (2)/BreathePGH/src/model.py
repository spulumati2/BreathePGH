import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import CHARTS, PROCESSED, RANDOM_STATE


NON_FEATURES = {
    "date",
    "target_date",
    "target_tomorrow_unhealthy",
    "tomorrow_aqi_max",
}


def _numeric_features(df):
    return [
        column
        for column in df.columns
        if (
            column not in NON_FEATURES
            and pd.api.types.is_numeric_dtype(df[column])
        )
    ]


def evaluate(y_true, y_pred, y_probability):
    results = {
        "accuracy": accuracy_score(
            y_true,
            y_pred,
        ),
        "precision": precision_score(
            y_true,
            y_pred,
            zero_division=0,
        ),
        "recall": recall_score(
            y_true,
            y_pred,
            zero_division=0,
        ),
        "f1": f1_score(
            y_true,
            y_pred,
            zero_division=0,
        ),
        "positive_rate": float(
            np.mean(y_true)
        ),
        "predicted_positive_rate": float(
            np.mean(y_pred)
        ),
        "n_test": int(
            len(y_true)
        ),
    }

    if pd.Series(y_true).nunique() == 2:
        results["roc_auc"] = roc_auc_score(
            y_true,
            y_probability,
        )

        results["pr_auc"] = average_precision_score(
            y_true,
            y_probability,
        )

    results["confusion_matrix"] = (
        confusion_matrix(
            y_true,
            y_pred,
            labels=[0, 1],
        )
        .tolist()
    )

    return results


def train_models(df):
    if len(df) < 100:
        raise ValueError(
            "At least 100 dated observations "
            "are required for modeling."
        )

    features = _numeric_features(df)

    if not features:
        raise ValueError(
            "No usable numeric model features were found."
        )

    leaked_features = (
        set(features)
        & NON_FEATURES
    )

    if leaked_features:
        raise AssertionError(
            "Future or target fields were found "
            "in the feature list: "
            f"{sorted(leaked_features)}"
        )

    split_index = int(
        len(df) * 0.70
    )

    train = (
        df.iloc[:split_index]
        .copy()
    )

    test = (
        df.iloc[split_index:]
        .copy()
    )

    X_train = train[features]
    X_test = test[features]

    y_train = (
        train[
            "target_tomorrow_unhealthy"
        ]
        .astype(int)
    )

    y_test = (
        test[
            "target_tomorrow_unhealthy"
        ]
        .astype(int)
    )

    if (
        y_train.nunique() < 2
        or y_test.nunique() < 2
    ):
        raise ValueError(
            "Training and test periods must each "
            "contain both target classes. "
            "Inspect the date range and target threshold."
        )
    models = {
        "dummy_most_frequent": Pipeline(
            steps=[
                (
                    "impute",
                    SimpleImputer(
                        strategy="median"
                    ),
                ),
                (
                    "model",
                    DummyClassifier(
                        strategy="most_frequent",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),

        "logistic_regression": Pipeline(
            steps=[
                (
                    "impute",
                    SimpleImputer(
                        strategy="median"
                    ),
                ),
                (
                    "scale",
                    StandardScaler(),
                ),
                (
                    "model",
                    LogisticRegression(
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),

        "random_forest": Pipeline(
            steps=[
                (
                    "impute",
                    SimpleImputer(
                        strategy="median"
                    ),
                ),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=400,
                        min_samples_leaf=4,
                        class_weight="balanced_subsample",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }
    
