from pathlib import Path
import json

import numpy as np
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
CHARTS = ROOT / "charts"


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
        background: linear-gradient(
            180deg,
            #f6f9fd 0%,
            #ffffff 45%
        );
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

    .hero {
        padding: 2.2rem;
        border-radius: 24px;
        background: linear-gradient(
            135deg,
            #0b1f33,
            #164a79 65%,
            #1677ff 145%
        );
        box-shadow: 0 18px 45px rgba(11,31,51,.16);
        margin-bottom: 1.4rem;
    }

    .hero h1 {
        color: white;
        font-size: 3.5rem;
        margin: .2rem 0;
    }

    .hero p {
        color: #dcecff;
        font-size: 1.08rem;
        max-width: 800px;
    }

    .eyebrow {
        color: #8fcaff;
        font-size: .78rem;
        font-weight: 700;
        letter-spacing: .14em;
        text-transform: uppercase;
    }

    .metric-card {
        background: white;
        border: 1px solid #dce3ec;
        border-radius: 18px;
        padding: 1.1rem;
        box-shadow: 0 8px 25px rgba(11,31,51,.06);
        height: 100%;
    }

    .metric-label {
        font-size: .76rem;
        color: #687386;
        font-weight: 700;
        letter-spacing: .08em;
        text-transform: uppercase;
    }

    .metric-value {
        font-size: 2rem;
        color: #0b1f33;
        font-weight: 800;
    }

    .metric-note {
        font-size: .84rem;
        color: #687386;
    }

    .callout {
        background: #effaf5;
        border-left: 5px solid #1f9d68;
        border-radius: 10px;
        padding: 1rem 1.1rem;
    }

    .warning {
        background: #fff8e8;
        border-left-color: #f59e0b;
    }

    .footer {
        text-align: center;
        color: #687386;
        font-size: .82rem;
        padding: 2rem 0 .5rem;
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
        "data": PROCESSED / "model_data.csv",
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

    return {
        "metrics": json.loads(
            files["metrics"].read_text(
                encoding="utf-8"
            )
        ),
        "data": pd.read_csv(
            files["data"],
            parse_dates=[
                "date",
                "target_date",
            ],
        ),
        "predictions": pd.read_csv(
            files["predictions"],
            parse_dates=[
                "date",
                "target_date",
            ],
        ),
        "importance": pd.read_csv(
            files["importance"]
        ),
    }, []


bundle, missing = load_data()


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown(
        "## 🌬️ BreathePGH"
    )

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

    st.markdown("---")

    st.caption(
        "Python · pandas · "
        "scikit-learn · Streamlit"
    )

    st.caption(
        "Target: next-day county AQI > 50"
    )

    st.caption(
        "Validation: oldest 70% train · "
        "newest 30% test"
    )

    st.markdown("---")

    st.markdown(
        "[View source on GitHub]"
        "(https://github.com/spulumati2/BreathePGH)"
    )

    st.markdown(
        "[Open live BreathePGH site]"
        "(https://breathepgh.streamlit.app/)"
    )


# ============================================================
# HERO
# ============================================================

st.markdown(
    """
    <div class="hero">
        <div class="eyebrow">
            Pittsburgh Environmental Data Science
        </div>

        <h1>
            BreathePGH
        </h1>

        <p>
            Using public air-quality and weather data
            to study whether machine learning can identify
            elevated Allegheny County AQI one day ahead.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# MISSING DEPLOYMENT FILES
# ============================================================

if bundle is None:
    st.error(
        "The website is running, but verified "
        "research result files are missing."
    )

    st.markdown(
        "### Missing files"
    )

    for filename in missing:
        st.code(filename)

    st.info(
        "Run the verified BreathePGH pipeline locally, "
        "then commit the selected processed result files "
        "to GitHub."
    )

    st.stop()


metrics = bundle["metrics"]
data = bundle["data"]
predictions = bundle["predictions"]
importance = bundle["importance"]


LABELS = {
    "dummy_most_frequent": "Dummy Baseline",
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
}


available_models = [
    key
    for key in LABELS
    if key in metrics
]


if not available_models:
    st.error(
        "No model results were found in metrics.json."
    )

    st.stop()


HEADLINE_MODEL = (
    "logistic_regression"
    if "logistic_regression" in metrics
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


def counts(model):
    cm = metrics[
        model
    ][
        "confusion_matrix"
    ]

    return {
        "tn": int(cm[0][0]),
        "fp": int(cm[0][1]),
        "fn": int(cm[1][0]),
        "tp": int(cm[1][1]),
    }


def card(
    label,
    value,
    note="",
):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">
                {label}
            </div>

            <div class="metric-value">
                {value}
            </div>

            <div class="metric-note">
                {note}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# OVERVIEW
# ============================================================

if page == "Overview":
    c = counts(
        HEADLINE_MODEL
    )

    cols = st.columns(4)

    with cols[0]:
        card(
            "Test Accuracy",
            pct(
                headline[
                    "accuracy"
                ]
            ),
            LABELS[
                HEADLINE_MODEL
            ],
        )

    with cols[1]:
        card(
            "Elevated-Day Recall",
            pct(
                headline[
                    "recall"
                ]
            ),
            (
                f"{c['tp']} of "
                f"{c['tp'] + c['fn']} detected"
            ),
        )

    with cols[2]:
        card(
            "Alert Precision",
            pct(
                headline[
                    "precision"
                ]
            ),
            "Correct elevated predictions",
        )

    with cols[3]:
        roc_auc = headline.get(
            "roc_auc"
        )

        card(
            "ROC-AUC",
            (
                f"{roc_auc:.3f}"
                if roc_auc is not None
                else "N/A"
            ),
            "Probability ranking",
        )

    st.markdown(
        "## Key result"
    )

    st.markdown(
        f"""
        <div class="callout">
        <b>
        {LABELS[HEADLINE_MODEL]} detected
        {c['tp']} of
        {c['tp'] + c['fn']}
        actual elevated-AQI test days.
        </b>
        <br>
        That corresponds to
        <b>{pct(headline['recall'])} recall</b>
        with
        <b>{pct(headline['accuracy'])} overall accuracy</b>.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        "## How the project works"
    )

    st.markdown(
        "**Allegheny County AQI + Pittsburgh Weather** "
        "→ **Data cleaning** "
        "→ **Feature engineering** "
        "→ **Chronological training** "
        "→ **Next-day evaluation**"
    )

    chart = (
        CHARTS
        / "aqi_over_time.png"
    )

    if chart.exists():
        st.image(
            str(chart),
            caption=(
                "Historical daily maximum AQI"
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
                    LABELS[key],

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
          ws)
        .set_index("Model")
    )

    st.dataframe(
        table.style.format(
            "{:.3f}"
        ),
        use_container_width=True,
    )

    model = st.selectbox(
        "Inspect model",
        available_models,
        format_func=lambda key:
            LABELS[key],
        index=available_models.index(
            HEADLINE_MODEL
        ),
    )

    model_counts = counts(
        model
    )

    cols = st.columns(4)

    with colscard(
            "True Positives",
            model_counts["tp"],
            "Elevated days detected",
        )

    with colscard(
            "False Negatives",
            model_counts["fn"],
            "Elevated days missed",
        )

    with colscard(
            "False Positives",
            model_counts["fp"],
            "False warnings",
        )

    with colscard(
            "True Negatives",
            model_counts["tn"],
            "Normal days identified",
        )

    st.markdown(
        "### Random Forest feature importance"
    )

    st.caption(
        "Feature importance shows model reliance, "
        "not causation."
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

        top = (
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
            top,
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
                    "Random Forest "
                    "confusion matrix"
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
        key
        for key in available_models
        if (
            f"{key}_prob"
            in predictions.columns
            and
            f"{key}_prediction"
            in predictions.columns
        )
    ]

    if not prediction_models:
        st.warning(
            "No prediction columns were found."
        )

        st.stop()

    model = st.selectbox(
        "Model",
        prediction_models,
        format_func=lambda key:
            LABELS[key],
        index=(
            prediction_models.index(
                HEADLINE_MODEL
            )
            if HEADLINE_MODEL
            in prediction_models
            else 0
        ),
    )

    probability_column = (
        f"{model}_prob"
    )

    prediction_column = (
        f"{model}_prediction"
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
        f"{len(display):,} held-out "
        "test predictions"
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
            "day's county maximum AQI will exceed 50."
        )

        st.markdown(
            "### Chronological validation"
        )

        st.write(
            "The oldest 70% of observations are "
            "used for training and the newest 30% "
            "for testing."
        )

        st.write(
            f"Training: "
            f"{meta.get('train_start', 'N/A')} "
            f"to "
            f"{meta.get('train_end', 'N/A')}"
        )

        st.write(
            f"Testing: "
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

    st.markdown(
        """
        <div class="callout warning">
        <b>
        BreathePGH is an educational
        research prototype.
        </b>
        <br>
        It is not an official air-quality
        forecast, health alert,
        or medical-advice system.
        </div>
        """,
        unsafe_allow_html=True,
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
                "association, not physical "
                "cause-and-effect."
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

st.markdown(
    """
    <div class="footer">
    BreathePGH · Educational AI/Data Science Research
    <br>
    For official air-quality guidance,
    use authoritative public-health
    and air-quality sources.
    </div>
    """,
    unsafe_allow_html=True,
)
