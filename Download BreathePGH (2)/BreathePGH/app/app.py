from pathlib import Path
import json

import numpy as np
import pandas as pd
import streamlit as st


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
CHARTS = ROOT / "charts"


# ============================================================
# PAGE SETUP
# ============================================================

st.set_page_config(
    page_title="BreathePGH | Pittsburgh Air Quality",
    page_icon="🌬️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# STYLING
# ============================================================

st.markdown(
    """
<style>
.stApp {
    background: linear-gradient(180deg, #f6f9fd 0%, #ffffff 45%);
}

.block-container {
    max-width: 1180px;
    padding-top: 1.4rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    color: #0b1f33;
}

[data-testid="stSidebar"] {
    background: #0b1f33;
}

[data-testid="stSidebar"] * {
    color: #f3f8fd;
}

[data-testid="stMetric"] {
    background: #ffffff;
    border: 1px solid #dce3ec;
    border-radius: 16px;
    padding: 1rem;
    box-shadow: 0 6px 20px rgba(11, 31, 51, 0.05);
}

[data-testid="stMetricValue"] {
    color: #0b1f33;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #dce3ec;
    border-radius: 12px;
    overflow: hidden;
}

.footer {
    text-align: center;
    color: #687386;
    font-size: 0.82rem;
    padding: 2rem 0 0.5rem;
}
</style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# LOAD VERIFIED RESULTS
# ============================================================

@st.cache_data(show_spinner=False)
def load_data():
    files = {
        "metrics": PROCESSED / "metrics.json",
        "model_data": PROCESSED / "model_data.csv",
        "predictions": PROCESSED / "predictions.csv",
        "importance": PROCESSED / "feature_importance.csv",
    }

    missing = [
        str(path.relative_to(ROOT))
        for path in files.values()
        if not path.exists()
    ]

    if missing:
        return None, missing

    data = {
        "metrics": json.loads(
            files["metrics"].read_text(encoding="utf-8")
        ),
        "model_data": pd.read_csv(
            files["model_data"],
            parse_dates=["date", "target_date"],
        ),
        "predictions": pd.read_csv(
            files["predictions"],
            parse_dates=["date", "target_date"],
        ),
        "importance": pd.read_csv(
            files["importance"]
        ),
    }

    return data, []


bundle, missing_files = load_data()


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.title("🌬️ BreathePGH")

    st.caption(
        "AI & Data Science research project"
    )

    page = st.radio(
        "Navigation",
        [
            "Overview",
            "Model Results",
            "Predictions",
            "Methodology",
            "Limitations",
        ],
        label_visibility="collapsed",
    )

    st.divider()

    st.caption(
        "Python · pandas · scikit-learn · Streamlit"
    )

    st.caption(
        "Target: next-day county AQI > 50"
    )

    st.caption(
        "Validation: oldest 70% train · newest 30% test"
    )

    st.divider()

    st.link_button(
        "View source on GitHub",
        "https://github.com/spulumati2/BreathePGH",
        use_container_width=True,
    )

    st.link_button(
        "Open live BreathePGH",
        "https://breathepgh.streamlit.app/",
        use_container_width=True,
    )


# ============================================================
# PAGE HEADER
# ============================================================

st.caption(
    "PITTSBURGH ENVIRONMENTAL DATA SCIENCE"
)

st.title(
    "🌬️ BreathePGH"
)

st.subheader(
    "Can machine learning anticipate elevated "
    "air-quality risk one day ahead?"
)

st.write(
    "BreathePGH uses public Allegheny County "
    "air-quality observations, Pittsburgh weather, "
    "recent AQI history, and seasonality to study "
    "whether tomorrow's county maximum AQI will exceed 50."
)

st.divider()


# ============================================================
# HANDLE MISSING RESULT FILES
# ============================================================

if bundle is None:
    st.error(
        "The website is running, but verified research "
        "result files are missing from this deployment."
    )

    st.markdown(
        "### Missing files"
    )

    for filename in missing_files:
        st.code(filename)

    st.info(
        "Run the verified BreathePGH pipeline locally, "
        "then commit these processed result files to GitHub."
    )

    st.stop()


metrics = bundle["metrics"]
model_data = bundle["model_data"]
predictions = bundle["predictions"]
importance = bundle["importance"]


# ============================================================
# MODEL CONFIGURATION
# ============================================================

MODEL_LABELS = {
    "dummy_most_frequent":
        "Dummy Baseline",

    "logistic_regression":
        "Logistic Regression",

    "random_forest":
        "Random Forest",
}


available_models = [
    model
    for model in MODEL_LABELS
    if model in metrics
]


if not available_models:
    st.error(
        "No model results were found in metrics.json."
    )

    st.stop()


HEADLINE_MODEL = (
    "logistic_regression"
    if "logistic_regression" in available_models
    else available_models[-1]
)


headline = metrics[
    HEADLINE_MODEL
]


# ============================================================
# HELPERS
# ============================================================

def pct(value):
    return f"{float(value) * 100:.1f}%"


def confusion_counts(model):
    matrix = metrics[
        model
    ][
        "confusion_matrix"
    ]

    return {
        "tn": int(matrix[0][0]),
        "fp": int(matrix[0][1]),
        "fn": int(matrix[1][0]),
        "tp": int(matrix[1][1]),
    }


# ============================================================
# OVERVIEW
# ============================================================

if page == "Overview":
    counts = confusion_counts(
        HEADLINE_MODEL
    )

    st.markdown(
        "## Verified test results"
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Test Accuracy",
            pct(
                headline[
                    "accuracy"
                ]
            ),
        )

    with col2:
        st.metric(
            "Elevated-Day Recall",
            pct(
                headline[
                    "recall"
                ]
            ),
        )

    with col3:
        st.metric(
            "Alert Precision",
            pct(
                headline[
                    "precision"
                ]
            ),
        )

    with col4:
        roc_auc = headline.get(
            "roc_auc"
        )

        st.metric(
            "ROC-AUC",
            (
                f"{roc_auc:.3f}"
                if roc_auc is not None
                else "N/A"
            ),
        )

    st.success(
        f"{MODEL_LABELS[HEADLINE_MODEL]} detected "
        f"{counts['tp']} of "
        f"{counts['tp'] + counts['fn']} "
        f"actual elevated-AQI test days. "
        f"That is {pct(headline['recall'])} recall "
        f"with {pct(headline['accuracy'])} "
        f"overall test accuracy."
    )

    st.markdown(
        "## How BreathePGH works"
    )

    step1, step2, step3, step4, step5 = (
        st.columns(5)
    )

    with step1:
        st.markdown(
            "**1. AQI**"
        )
        st.caption(
            "Allegheny County monitoring data"
        )

    with step2:
        st.markdown(
            "**2. Weather**"
        )
        st.caption(
            "Temperature, precipitation and wind"
        )

    with step3:
        st.markdown(
            "**3. Features**"
        )
        st.caption(
            "Lags, rolling averages and seasonality"
        )

    with step4:
        st.markdown(
            "**4. Models**"
        )
        st.caption(
            "Dummy, Logistic Regression and Random Forest"
        )

    with step5:
        st.markdown(
            "**5. Test**"
        )
        st.caption(
            "Newest 30% held out chronologically"
        )

    chart = (
        CHARTS
        / "aqi_over_time.png"
    )

    if chart.exists():
        st.image(
            str(chart),
            caption=(
                "Historical Allegheny County "
                "daily maximum AQI"
            ),
            use_container_width=True,
        )


# ============================================================
# MODEL RESULTS
# ============================================================

elif page == "Model Results":
    st.markdown(
        "## Model comparison"
    )

    rows = []

    for key in available_models:
        model_metrics = metrics[
            key
        ]

        rows.append(
            {
                "Model":
                    MODEL_LABELS[key],

                "Accuracy":
                    model_metrics[
                        "accuracy"
                    ],

                "Precision":
                    model_metrics[
                        "precision"
                    ],

                "Recall":
                    model_metrics[
                        "recall"
                    ],

                "F1":
                    model_metrics[
                        "f1"
                    ],

                "ROC-AUC":
                    model_metrics.get(
                        "roc_auc"
                    ),

                "PR-AUC":
                    model_metrics.get(
                        "pr_auc"
                    ),
            }
        )

    comparison = (
        pd.DataFrame(rows)
        .set_index("Model")
    )

    st.dataframe(
        comparison.style.format(
            "{:.3f}"
        ),
        use_container_width=True,
    )

    selected_model = st.selectbox(
        "Inspect a model",
        available_models,
        index=available_models.index(
            HEADLINE_MODEL
        ),
        format_func=lambda model:
            MODEL_LABELS[model],
    )

    selected_metrics = metrics[
        selected_model
    ]

    counts = confusion_counts(
        selected_model
    )

    st.markdown(
        f"### {MODEL_LABELS[selected_model]}"
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "True Positives",
            counts["tp"],
        )

    with col2:
        st.metric(
            "False Negatives",
            counts["fn"],
        )

    with col3:
        st.metric(
            "False Positives",
            counts["fp"],
        )

    with col4:
        st.metric(
            "True Negatives",
            counts["tn"],
        )

    stat1, stat2, stat3 = st.columns(3)

    with stat1:
        st.metric(
            "Accuracy",
            pct(
                selected_metrics[
                    "accuracy"
                ]
            ),
        )

    with stat2:
        st.metric(
            "Recall",
            pct(
                selected_metrics[
                    "recall"
                ]
            ),
        )

    with stat3:
        st.metric(
            "F1",
            pct(
                selected_metrics[
                    "f1"
                ]
            ),
        )

    st.markdown(
        "### Random Forest feature importance"
    )

    st.caption(
        "Feature importance reflects predictive "
        "model reliance, not proof of causation."
    )

    if importance.empty:
        st.info(
            "Feature-importance data is unavailable."
        )

    else:
        maximum_features = min(
            25,
            len(importance),
        )

        minimum_features = (
            1
            if maximum_features < 5
            else 5
        )

        default_features = min(
            15,
            maximum_features,
        )

        top_n = st.slider(
            "Number of features",
            min_value=minimum_features,
            max_value=maximum_features,
            value=default_features,
        )

        top_features = (
            importance
            .head(top_n)
            .sort_values(
                "importance"
            )
            .set_index(
                "feature"
            )
        )

        st.bar_chart(
            top_features,
            horizontal=True,
        )

    left, right = st.columns(2)

    with left:
        confusion_chart = (
            CHARTS
            / "confusion_matrix.png"
        )

        if confusion_chart.exists():
            st.image(
                str(
                    confusion_chart
                ),
                caption=(
                    "Random Forest confusion matrix"
                ),
                use_container_width=True,
            )

    with right:
        pr_chart = (
            CHARTS
            / "precision_recall.png"
        )

        if pr_chart.exists():
            st.image(
                str(
                    pr_chart
                ),
                caption=(
                    "Random Forest "
                    "precision-recall curve"
                ),
                use_container_width=True,
            )


# ============================================================
# PREDICTIONS
# ============================================================

elif page == "Predictions":
    st.markdown(
        "## Explore held-out predictions"
    )

    prediction_models = [
        model
        for model in available_models
        if (
            f"{model}_prob"
            in predictions.columns
            and
            f"{model}_prediction"
            in predictions.columns
        )
    ]

    if not prediction_models:
        st.warning(
            "No prediction columns were found."
        )

        st.stop()

    selected_model = st.selectbox(
        "Model",
        prediction_models,
        index=(
            prediction_models.index(
                HEADLINE_MODEL
            )
            if HEADLINE_MODEL
            in prediction_models
            else 0
        ),
        format_func=lambda model:
            MODEL_LABELS[model],
    )

    probability_column = (
        f"{selected_model}_prob"
    )

    prediction_column = (
        f"{selected_model}_prediction"
    )

    actual = (
        predictions[
            "target_tomorrow_unhealthy"
        ]
        .astype(int)
    )

    predicted = (
        predictions[
            prediction_column
        ]
        .astype(int)
    )

    result = np.where(
        actual == predicted,
        "Correct",
        np.where(
            (
                (actual == 0)
                & (predicted == 1)
            ),
            "False Positive",
            "False Negative",
        ),
    )

    display = (
        predictions
        .copy()
    )

    display[
        "Result"
    ] = result

    choices = st.multiselect(
        "Show",
        [
            "Correct",
            "False Positive",
            "False Negative",
        ],
        default=[
            "Correct",
            "False Positive",
            "False Negative",
        ],
    )

    display = display[
        display[
            "Result"
        ]
        .isin(
            choices
        )
    ]

    st.caption(
        f"{len(display):,} held-out test predictions"
    )

    st.dataframe(
        display[
            [
                "date",
                "target_date",
                "target_tomorrow_unhealthy",
                probability_column,
                prediction_column,
                "Result",
            ]
        ]
        .sort_values(
            "target_date",
            ascending=False,
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.info(
        "These are experimental model outputs, "
        "not official air-quality forecasts."
    )


# ============================================================
# METHODOLOGY
# ============================================================

elif page == "Methodology":
    meta = metrics.get(
        "_metadata",
        {},
    )

    st.markdown(
        "## Research methodology"
    )

    left, right = st.columns(2)

    with left:
        st.markdown(
            "### Prediction task"
        )

        st.write(
            "At the end of the current calendar day, "
            "estimate whether the exact next calendar "
            "day's Allegheny County maximum AQI "
            "will exceed 50."
        )

        st.markdown(
            "### Chronological validation"
        )

        st.write(
            "The oldest 70% of observations are "
            "used for training. The newest 30% "
            "are reserved for testing."
        )

        st.write(
            f"Training period: "
            f"{meta.get('train_start', 'N/A')} "
            f"to "
            f"{meta.get('train_end', 'N/A')}"
        )

        st.write(
            f"Testing period: "
            f"{meta.get('test_start', 'N/A')} "
            f"to "
            f"{meta.get('test_end', 'N/A')}"
        )

    with right:
        st.markdown(
            "### Models"
        )

        st.markdown(
            "1. **Dummy Baseline**\n"
            "2. **Logistic Regression**\n"
            "3. **Random Forest — 400 trees**"
        )

        st.markdown(
            "### Evaluation metrics"
        )

        st.write(
            "Accuracy · Precision · Recall · "
            "F1 · ROC-AUC · PR-AUC · "
            "Confusion Matrix"
        )

    st.markdown(
        "### Features"
    )

    features = meta.get(
        "features",
        [],
    )

    if features:
        st.write(
            ", ".join(
                features
            )
        )

    else:
        st.info(
            "Feature metadata is unavailable."
        )

    dropped_features = meta.get(
        "dropped_all_missing_training_features",
        [],
    )

    if dropped_features:
        st.info(
            "Features removed because they contained "
            "no usable training values: "
            + ", ".join(
                dropped_features
            )
        )


# ============================================================
# LIMITATIONS
# ============================================================

elif page == "Limitations":
    st.markdown(
        "## What BreathePGH cannot do"
    )

    st.warning(
        "**BreathePGH is an educational research prototype.** "
        "It is not an official air-quality forecast, "
        "health-alert system, or medical-advice tool."
    )

    limitations = {
        "Preliminary monitor data":
            (
                "Some source readings may contain "
                "monitoring or equipment issues."
            ),

        "Neighborhood differences":
            (
                "County maximum AQI does not describe "
                "every neighborhood or individual "
                "exposure equally."
            ),

        "Weather geography":
            (
                "Weather currently represents one "
                "central Pittsburgh coordinate while "
                "AQI is county-wide."
            ),

        "Rare events":
            (
                "Wildfire smoke and unusual pollution "
                "events may behave differently from "
                "historical patterns."
            ),

        "Prediction is not causation":
            (
                "Feature importance indicates predictive "
                "association, not physical cause-and-effect."
            ),

        "Test-set discipline":
            (
                "The held-out test data should not be "
                "repeatedly used to tune models "
                "or thresholds."
            ),
    }

    for title, text in (
        limitations.items()
    ):
        st.markdown(
            f"### {title}"
        )

        st.write(
            text
        )

    st.markdown(
        "### Next research step"
    )

    st.write(
        "Introduce a separate validation period, "
        "compare AQI-only against AQI-plus-weather "
        "models, and analyze false negatives before "
        "reporting another final-test result."
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "BreathePGH · Educational AI/Data Science Research · "
    "For official air-quality guidance, use authoritative "
    "public-health and air-quality sources."
)
