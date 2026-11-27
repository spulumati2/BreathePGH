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
    # Remove features that contain no usable values in the
    # training period. These cannot contribute to learning.
    all_missing_training_features = [
        feature
        for feature in features
        if X_train[feature].isna().all()
    ]

    valid_features = [
        feature
        for feature in features
        if feature not in all_missing_training_features
    ]

    if not valid_features:
        raise ValueError(
            "All model features are empty "
            "in the training period."
        )

    # Restrict the train/test matrices to usable features.
    X_train = X_train[valid_features]
    X_test = X_test[valid_features]

    metrics = {
        "_metadata": {
            "prediction_cutoff":
                "end of current calendar day",

            "target":
                "next calendar day county maximum AQI > 50",

            "train_start":
                str(train["date"].min().date()),

            "train_end":
                str(train["date"].max().date()),

            "test_start":
                str(test["date"].min().date()),

            "test_end":
                str(test["date"].max().date()),

            "n_train":
                int(len(train)),

            "n_test":
                int(len(test)),

            "features":
                valid_features,

            "dropped_all_missing_training_features":
                all_missing_training_features,
        }
    }

    predictions = test[
        [
            "date",
            "target_date",
            "target_tomorrow_unhealthy",
        ]
    ].copy()

    # Train and evaluate all three models.
    for model_name, model in models.items():

        model.fit(
            X_train,
            y_train,
        )

        probabilities = (
            model.predict_proba(
                X_test
            )[:, 1]
        )

        predicted_class = (
            probabilities >= 0.5
        ).astype(int)

        metrics[model_name] = evaluate(
            y_test,
            predicted_class,
            probabilities,
        )

        predictions[
            f"{model_name}_prob"
        ] = probabilities

        predictions[
            f"{model_name}_prediction"
        ] = predicted_class

        joblib.dump(
            model,
            PROCESSED / f"{model_name}.joblib",
        )

    # Save predictions.
    predictions.to_csv(
        PROCESSED / "predictions.csv",
        index=False,
    )

    # Save metrics.
    (
        PROCESSED / "metrics.json"
    ).write_text(
        json.dumps(
            metrics,
            indent=2,
        )
    )

    # Random Forest feature importance.
    random_forest = (
        models["random_forest"]
        .named_steps["model"]
    )

    importance_values = (
        random_forest.feature_importances_
    )

    if len(valid_features) != len(importance_values):
        raise ValueError(
            "Feature-name count does not match "
            "Random Forest importance count: "
            f"{len(valid_features)} names vs "
            f"{len(importance_values)} importances."
        )

    importance = (
        pd.DataFrame(
            {
                "feature":
                    valid_features,

                "importance":
                    importance_values,
            }
        )
        .sort_values(
            "importance",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    importance.to_csv(
        PROCESSED / "feature_importance.csv",
        index=False,
    )

    return (
        metrics,
        predictions,
        importance,
        y_test,
    )


def charts(
    df,
    metrics,
    predictions,
    importance,
    y_test,
):
    """Generate the five primary BreathePGH charts."""

    CHARTS.mkdir(
        parents=True,
        exist_ok=True,
    )

    # 1. Historical AQI
    plt.figure(figsize=(10, 4))

    plt.plot(
        df["date"],
        df["aqi_max"],
        linewidth=0.8,
    )

    plt.axhline(
        50,
        color="orange",
        linestyle="--",
        label="AQI 50 threshold",
    )

    plt.title(
        "Allegheny County Daily Maximum AQI"
    )

    plt.xlabel("Date")
    plt.ylabel("AQI")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        CHARTS / "aqi_over_time.png",
        dpi=180,
    )

    plt.close()

    # 2. Monthly elevated-AQI rate
    monthly = (
        df.groupby(
            df["date"].dt.month
        )[
            "target_tomorrow_unhealthy"
        ]
        .mean()
        * 100
    )

    plt.figure(figsize=(8, 4))

    monthly.plot(
        kind="bar"
    )

    plt.title(
        "Next-Day Elevated-AQI Rate "
        "by Current Month"
    )

    plt.xlabel("Current month")
    plt.ylabel(
        "Next-day AQI > 50 (%)"
    )

    plt.tight_layout()

    plt.savefig(
        CHARTS / "monthly_unhealthy_rate.png",
        dpi=180,
    )

    plt.close()

    # 3. Random Forest confusion matrix
    confusion = np.array(
        metrics[
            "random_forest"
        ][
            "confusion_matrix"
        ]
    )

    plt.figure(figsize=(4, 4))

    plt.imshow(
        confusion,
        cmap="Blues",
    )

    plt.xticks(
        [0, 1],
        ["≤50", ">50"],
    )

    plt.yticks(
        [0, 1],
        ["≤50", ">50"],
    )

    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    for row in range(2):
        for column in range(2):
            plt.text(
                column,
                row,
                confusion[row, column],
                ha="center",
                va="center",
            )

    plt.title(
        "Random Forest Confusion Matrix"
    )

    plt.tight_layout()

    plt.savefig(
        CHARTS / "confusion_matrix.png",
        dpi=180,
    )

    plt.close()

    # 4. Precision-recall curve
    (
        precision_values,
        recall_values,
        _,
    ) = precision_recall_curve(
        y_test,
        predictions[
            "random_forest_prob"
        ],
    )

    plt.figure(figsize=(5, 4))

    plt.plot(
        recall_values,
        precision_values,
        label="Random Forest",
    )

    positive_rate = float(
        np.mean(y_test)
    )

    plt.axhline(
        positive_rate,
        color="gray",
        linestyle="--",
        label="Positive-rate baseline",
    )

    plt.title(
        "Random Forest Precision-Recall"
    )

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        CHARTS / "precision_recall.png",
        dpi=180,
    )

    plt.close()

    # 5. Random Forest feature importance
    top_features = (
        importance
        .head(15)
        .sort_values(
            "importance"
        )
    )

    plt.figure(figsize=(8, 5))

    plt.barh(
        top_features["feature"],
        top_features["importance"],
    )

    plt.title(
        "Random Forest "
        "Impurity-Based Feature Importance"
    )

    plt.xlabel("Importance")
    plt.tight_layout()

    plt.savefig(
        CHARTS / "feature_importance.png",
        dpi=180,
    )

    plt.close()
