from pathlib import Path
import re

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


# --------------------------------------------------
# Paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "videos_features.csv"

METRICS_PATH = PROJECT_ROOT / "outputs" / "model_metrics.csv"

PREDICTIONS_PATH = PROJECT_ROOT / "outputs" / "model_test_predictions.csv"

IMPORTANCE_PATH = PROJECT_ROOT / "outputs" / "permutation_importance.csv"

MODEL_PATH = PROJECT_ROOT / "outputs" / "models" / "best_model.joblib"


# --------------------------------------------------
# Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="YouTube Outperformance Analytics", page_icon="📈", layout="wide"
)


# --------------------------------------------------
# Data loading
# --------------------------------------------------


@st.cache_data
def load_data():

    data = pd.read_csv(DATA_PATH)

    data["published_at"] = pd.to_datetime(data["published_at"], utc=True)

    metrics = pd.read_csv(METRICS_PATH)

    predictions = pd.read_csv(PREDICTIONS_PATH)

    importance = pd.read_csv(IMPORTANCE_PATH)

    return (data, metrics, predictions, importance)


@st.cache_resource
def load_model():

    return joblib.load(MODEL_PATH)


data, metrics, predictions, importance = load_data()

model = load_model()


# --------------------------------------------------
# Helper functions
# --------------------------------------------------


def uppercase_ratio(text):

    letters = [character for character in text if character.isalpha()]

    if not letters:
        return 0.0

    return sum(character.isupper() for character in letters) / len(letters)


# --------------------------------------------------
# Title
# --------------------------------------------------

st.title("YouTube Outperformance Analytics")

st.caption(
    "Analyzing video performance relative to each " "creator's typical viewership."
)


# --------------------------------------------------
# Tabs
# --------------------------------------------------

overview_tab, channel_tab, drivers_tab, model_tab = st.tabs(
    ["Executive Overview", "Channel Explorer", "Performance Drivers", "Model & Scorer"]
)


# ==================================================
# Executive Overview
# ==================================================

with overview_tab:

    st.header("Executive Overview")

    column1, column2, column3, column4 = st.columns(4)

    column1.metric("Videos Analyzed", f"{len(data):,}")

    column2.metric("Channels", data["channel_id"].nunique())

    column3.metric("Breakout Videos", f"{data['breakout'].sum():,}")

    column4.metric(
        "Median Outperformance", f"{data['outperformance_ratio'].median():.2f}×"
    )

    st.subheader("Top Breakout Videos")

    top_videos = (
        data[
            [
                "configured_channel_name",
                "title",
                "view_count",
                "channel_median_views",
                "outperformance_ratio",
            ]
        ]
        .sort_values("outperformance_ratio", ascending=False)
        .head(15)
        .copy()
    )

    top_videos.columns = [
        "Channel",
        "Video",
        "Views",
        "Channel Median Views",
        "Outperformance",
    ]

    st.dataframe(top_videos, use_container_width=True, hide_index=True)

    distribution_figure = px.histogram(
        data,
        x="log_outperformance",
        nbins=40,
        title=("Distribution of " "Channel-Normalized Performance"),
    )

    distribution_figure.add_vline(x=0, line_dash="dash")

    st.plotly_chart(distribution_figure, use_container_width=True)


# ==================================================
# Channel Explorer
# ==================================================

with channel_tab:

    st.header("Channel Explorer")

    channel_names = sorted(data["configured_channel_name"].dropna().unique())

    selected_channel = st.selectbox("Select a channel", channel_names)

    channel_data = data[data["configured_channel_name"] == selected_channel].copy()

    channel_data = channel_data.sort_values("published_at")

    channel_median = channel_data["channel_median_views"].median()

    breakout_rate = channel_data["breakout"].mean() * 100

    highest_video = channel_data.sort_values(
        "outperformance_ratio", ascending=False
    ).iloc[0]

    c1, c2, c3 = st.columns(3)

    c1.metric("Typical Views", f"{channel_median:,.0f}")

    c2.metric("Breakout Rate", f"{breakout_rate:.1f}%")

    c3.metric(
        "Largest Outperformance", (f"{highest_video['outperformance_ratio']:.2f}×")
    )

    channel_figure = px.scatter(
        channel_data,
        x="published_at",
        y="outperformance_ratio",
        hover_name="title",
        title=(f"{selected_channel}: " "Relative Video Performance"),
    )

    channel_figure.add_hline(y=1, line_dash="dash")

    st.plotly_chart(channel_figure, use_container_width=True)

    st.subheader("Videos")

    channel_table = channel_data[
        ["title", "published_at", "view_count", "outperformance_ratio"]
    ].copy()

    channel_table.columns = ["Video", "Published", "Views", "Outperformance"]

    st.dataframe(
        channel_table.sort_values("Outperformance", ascending=False),
        use_container_width=True,
        hide_index=True,
    )


# ==================================================
# Performance Drivers
# ==================================================

with drivers_tab:

    st.header("Performance Drivers")

    st.subheader("Permutation Feature Importance")

    importance_plot_data = importance.sort_values("importance_mean", ascending=True)

    importance_figure = px.bar(
        importance_plot_data,
        x="importance_mean",
        y="feature",
        orientation="h",
        title=("Model Performance Loss " "When Each Feature Is Shuffled"),
    )

    st.plotly_chart(importance_figure, use_container_width=True)

    st.subheader("Video Duration vs. Performance")

    duration_figure = px.scatter(
        data,
        x="duration_minutes",
        y="log_outperformance",
        hover_name="title",
        title=("Video Duration and " "Relative Performance"),
    )

    duration_figure.add_hline(y=0, line_dash="dash")

    st.plotly_chart(duration_figure, use_container_width=True)

    st.subheader("Median Performance by Upload Day")

    weekday_order = [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
    ]

    weekday_data = data.groupby("upload_weekday", as_index=False)[
        "outperformance_ratio"
    ].median()

    weekday_data["upload_weekday"] = pd.Categorical(
        weekday_data["upload_weekday"], categories=weekday_order, ordered=True
    )

    weekday_data = weekday_data.sort_values("upload_weekday")

    weekday_figure = px.bar(
        weekday_data,
        x="upload_weekday",
        y="outperformance_ratio",
        title=("Median Relative Performance " "by Upload Weekday"),
    )

    weekday_figure.add_hline(y=1, line_dash="dash")

    st.plotly_chart(weekday_figure, use_container_width=True)


# ==================================================
# Model and Scorer
# ==================================================

with model_tab:

    st.header("Predictive Model")

    st.subheader("Model Comparison")

    st.dataframe(metrics, use_container_width=True, hide_index=True)

    st.subheader("Actual vs. Predicted Performance")

    prediction_figure = px.scatter(
        predictions,
        x="log_outperformance",
        y="predicted_log_outperformance",
        hover_name="title",
        title=("Actual vs. Predicted " "Log2 Outperformance"),
    )

    plot_min = min(
        predictions["log_outperformance"].min(),
        predictions["predicted_log_outperformance"].min(),
    )

    plot_max = max(
        predictions["log_outperformance"].max(),
        predictions["predicted_log_outperformance"].max(),
    )

    prediction_figure.add_shape(
        type="line",
        x0=plot_min,
        y0=plot_min,
        x1=plot_max,
        y1=plot_max,
        line=dict(dash="dash"),
    )

    st.plotly_chart(prediction_figure, use_container_width=True)

    st.divider()

    st.header("Video Concept Scorer")

    st.caption(
        "Estimate relative performance for a "
        "hypothetical video using the trained model."
    )

    scorer_channel = st.selectbox("Creator", channel_names, key="scorer_channel")

    scorer_title = st.text_input(
        "Proposed title", value="I Tried Something Completely Ridiculous"
    )

    scorer_duration = st.number_input(
        "Video duration (minutes)", min_value=3.0, max_value=240.0, value=15.0, step=1.0
    )

    scorer_age = st.number_input(
        "Evaluation age (days after upload)",
        min_value=90,
        max_value=730,
        value=365,
        step=30,
    )

    scorer_weekday = st.selectbox(
        "Upload weekday",
        ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
    )

    scorer_hour = st.slider("Upload hour (UTC)", min_value=0, max_value=23, value=18)

    scorer_month = st.slider("Upload month", min_value=1, max_value=12, value=9)

    scorer_description_length = st.number_input(
        "Description length (characters)",
        min_value=0,
        max_value=10000,
        value=500,
        step=100,
    )

    scorer_tag_count = st.number_input(
        "Number of tags", min_value=0, max_value=100, value=10, step=1
    )

    selected_channel_row = data[data["configured_channel_name"] == scorer_channel].iloc[
        0
    ]

    scorer_channel_id = selected_channel_row["channel_id"]

    scorer_channel_median = selected_channel_row["channel_median_views"]

    if st.button("Score Video Concept"):

        scorer_row = pd.DataFrame(
            [
                {
                    "duration_minutes": scorer_duration,
                    "video_age_days": scorer_age,
                    "title_characters": len(scorer_title),
                    "title_words": len(scorer_title.split()),
                    "title_has_question": int("?" in scorer_title),
                    "title_has_exclamation": int("!" in scorer_title),
                    "title_has_number": int(bool(re.search(r"\d", scorer_title))),
                    "title_uppercase_ratio": uppercase_ratio(scorer_title),
                    "upload_hour": scorer_hour,
                    "upload_month": scorer_month,
                    "description_length": scorer_description_length,
                    "tag_count": scorer_tag_count,
                    "channel_id": scorer_channel_id,
                    "upload_weekday": scorer_weekday,
                }
            ]
        )

        predicted_log = model.predict(scorer_row)[0]

        predicted_ratio = float(np.power(2, predicted_log))

        estimated_views = predicted_ratio * scorer_channel_median

        result_column1, result_column2 = st.columns(2)

        result_column1.metric(
            "Estimated Relative Performance", f"{predicted_ratio:.2f}×"
        )

        result_column2.metric("Estimated Views", f"{estimated_views:,.0f}")

        if predicted_ratio >= 2:

            st.success(
                "The model estimates performance "
                "above the project's 2× breakout threshold."
            )

        elif predicted_ratio >= 1:

            st.info(
                "The model estimates performance "
                "above the creator's typical baseline."
            )

        else:

            st.warning(
                "The model estimates performance "
                "below the creator's typical baseline."
            )
