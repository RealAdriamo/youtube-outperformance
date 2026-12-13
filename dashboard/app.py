"""Interactive final dashboard: streamlit run dashboard/app.py."""

from pathlib import Path
import sys, json
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from scenario import score_scenarios
from temporal_upgrade import predict_temporal

OUT = ROOT / "outputs/advanced"
st.set_page_config(
    page_title="YouTube | Outperformance Lab", layout="wide", page_icon="📊"
)


@st.cache_data
def read(name):
    return pd.read_csv(OUT / name)


@st.cache_data
def dataset():
    return pd.read_csv(ROOT / "data/processed/videos_features.csv")


@st.cache_resource
def models():
    return (
        joblib.load(OUT / "training_only_model.joblib"),
        joblib.load(OUT / "breakout_model.joblib"),
        joblib.load(OUT / "temporal_model.joblib"),
    )


d = dataset()
p = read("training_only_predictions.csv")
s = json.loads((OUT / "summary.json").read_text())
m = read("training_only_test_metrics.csv")
win = m[m.selected].iloc[0]
b = read("breakout_predictions.csv")
pp = p.merge(b, on="video_id")
old = pd.read_csv(ROOT / "outputs/model_metrics.csv")
orig = read("original_snapshot_test_metrics.csv")
ow = orig[orig.selected].iloc[0]
new_metrics = read("temporal_test_metrics.csv")
new_win = new_metrics[new_metrics.selected].iloc[0]
st.title("YouTube Outperformance")
a, c, e, f = st.columns(4)
a.metric("Eligible videos", f"{s['eligible_rows']:,}")
c.metric("Balanced sample", f"{len(d):,}")
e.metric("Channels", d.channel_id.nunique())
f.metric("Refined metadata R²", f"{new_win.r2:.3f}")
page = st.sidebar.radio(
    "Workspace",
    [
        "Executive overview",
        "Video explorer",
        "Content patterns",
        "Model evaluation",
        "Breakout prioritization",
        "Scenario lab",
        "Methodology",
    ],
)
if page == "Executive overview":
    st.header("Compare creators on a common scale")
    st.markdown(
        "**Outperformance = views ÷ channel median views.** A ratio of 2× is a breakout; log₂(1×) = 0. The descriptive baseline uses all eligible videos; model evaluation also uses an earlier-video-only reference."
    )
    col1, col2 = st.columns(2)
    col1.plotly_chart(
        px.histogram(
            d,
            x="log_outperformance",
            nbins=45,
            title="Relative performance distribution",
        ),
        use_container_width=True,
    )
    col2.plotly_chart(
        px.scatter(
            d,
            x="view_count",
            y="outperformance_ratio",
            log_x=True,
            log_y=True,
            color="sample_group",
            hover_name="title",
            title="Raw views are not relative success",
        ).update_yaxes(
            tickmode="array",
            tickvals=[0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10],
            ticktext=["0.05×", "0.1×", "0.2×", "0.5×", "1×", "2×", "5×", "10×"],
        ),
        use_container_width=True,
    )
    st.markdown(
        f"**Model development:** the initial random forest achieved R² {old.loc[old.model.eq('Random Forest'),'r2'].iloc[0]:.3f}; the refined metadata ensemble achieved {new_win.r2:.3f} using a training-only reference. The final engagement estimator achieved {read('engagement_upgrade_test.csv').loc[lambda t:t.selected,'r2'].iloc[0]:.3f} using same-snapshot likes and comments."
    )
elif page == "Video explorer":
    groups = st.multiselect(
        "Content groups",
        sorted(d.sample_group.unique()),
        default=sorted(d.sample_group.unique()),
    )
    z = d[d.sample_group.isin(groups)]
    channels = st.multiselect(
        "Channels (empty = all selected groups)", sorted(z.channel_title.unique())
    )
    z = z[z.channel_title.isin(channels)] if channels else z
    lo, hi = st.slider(
        "Duration in minutes",
        3,
        max(4, int(np.ceil(d.duration_minutes.max()))),
        (3, int(np.ceil(d.duration_minutes.max()))),
    )
    z = z[z.duration_minutes.between(lo, hi)]
    q = st.text_input("Search title")
    z = z[z.title.str.contains(q, case=False, regex=False, na=False)]
    a, c, e = st.columns(3)
    a.metric("Videos", len(z))
    c.metric(
        "Median ratio", f"{z.outperformance_ratio.median():.2f}×" if len(z) else "—"
    )
    e.metric("Breakout rate", f"{z.breakout.mean():.1%}" if len(z) else "—")
    st.plotly_chart(
        px.scatter(
            z,
            x="duration_minutes",
            y="outperformance_ratio",
            color="channel_title",
            log_y=True,
            hover_name="title",
            title="Explore performance by duration",
        ).update_yaxes(
            tickmode="array",
            tickvals=[0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10],
            ticktext=["0.05×", "0.1×", "0.2×", "0.5×", "1×", "2×", "5×", "10×"],
        ),
        use_container_width=True,
    )
    cols_ = [
        "channel_title",
        "title",
        "published_at",
        "view_count",
        "outperformance_ratio",
        "duration_minutes",
    ]
    st.dataframe(
        z[cols_].sort_values("outperformance_ratio", ascending=False), hide_index=True
    )
    st.download_button(
        "Export filtered videos",
        z[cols_].to_csv(index=False),
        "filtered_videos.csv",
        "text/csv",
    )
elif page == "Content patterns":
    patterns = read("content_patterns.csv")
    f = st.selectbox("Feature", patterns.feature.unique())
    z = patterns[patterns.feature.eq(f)].copy()
    z["upper"] = z.median_high - z.median_ratio
    z["lower"] = z.median_ratio - z.median_low
    st.plotly_chart(
        px.bar(
            z,
            x="level",
            y="median_ratio",
            error_y="upper",
            error_y_minus="lower",
            hover_data=["n", "channels", "breakout_rate"],
            title="Median relative performance (channel bootstrap intervals)",
        ),
        use_container_width=True,
    )
    st.dataframe(z, hide_index=True)
elif page == "Model evaluation":
    from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

    st.header("From initial prediction to engagement estimation")
    st.markdown(
        "Three models show the progression of the project: the initial random forest, a refined metadata ensemble, and the final engagement-based estimator."
    )
    meta = p[["video_id", "sample_group", "title"]]
    initial = pd.read_csv(ROOT / "outputs/model_test_predictions.csv")
    initial = (
        initial[["video_id", "log_outperformance", "predicted_log_outperformance"]]
        .rename(
            columns={
                "log_outperformance": "actual",
                "predicted_log_outperformance": "prediction",
            }
        )
        .merge(meta, on="video_id", validate="one_to_one")
    )
    refined = read("temporal_selected_predictions.csv")[
        ["video_id", "actual", "prediction"]
    ].merge(meta, on="video_id", validate="one_to_one")
    em = read("engagement_upgrade_test.csv")
    name = em.loc[em.selected, "model"].iloc[0]
    engagement = (
        read("engagement_upgrade_predictions.csv")[["video_id", "actual", name]]
        .rename(columns={name: "prediction"})
        .merge(meta, on="video_id", validate="one_to_one")
    )
    options = {
        "1. Initial random forest": initial,
        "2. Refined metadata ensemble": refined,
        "3. Engagement estimator (post-publication)": engagement,
    }
    inputs = [
        "Basic video metadata",
        "Expanded metadata and creator-specific text",
        "Metadata, likes and comments",
    ]
    targets = [
        "Original snapshot",
        "Training-only reference",
        "Training-only reference",
    ]
    comparison = pd.DataFrame(
        [
            {
                "Model": label,
                "Inputs": inputs[i],
                "Reference": targets[i],
                "R²": r2_score(v.actual, v.prediction),
                "MAE": mean_absolute_error(v.actual, v.prediction),
                "RMSE": np.sqrt(mean_squared_error(v.actual, v.prediction)),
            }
            for i, (label, v) in enumerate(options.items())
        ]
    )
    fig = px.bar(
        comparison,
        x="R²",
        y="Model",
        orientation="h",
        text_auto=".3f",
        color="Model",
        title="Three stages of model development",
        hover_data=["Inputs", "Reference", "MAE", "RMSE"],
    )
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(showlegend=False, height=320)
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(comparison.round(3), hide_index=True)
    st.caption(
        "Evaluation: same 352 video IDs across models; reused holdout. Model inputs and reference definitions are shown in the table."
    )
    st.subheader("Prediction diagnostics")
    selected = st.selectbox("Model to visualize", list(options))
    z = options[selected]
    a1, a2, a3, a4 = st.columns(4)
    a1.metric("R²", f"{r2_score(z.actual,z.prediction):.3f}")
    a2.metric("MAE", f"{mean_absolute_error(z.actual,z.prediction):.3f}")
    a3.metric("Prediction SD", f"{z.prediction.std():.3f}")
    a4.metric("Observed SD", f"{z.actual.std():.3f}")
    low = float(
        min(min(v.actual.min(), v.prediction.min()) for v in options.values()) - 0.15
    )
    high = float(
        max(max(v.actual.max(), v.prediction.max()) for v in options.values()) + 0.15
    )
    fig = px.scatter(
        z,
        x="actual",
        y="prediction",
        color="sample_group",
        hover_name="title",
        title="Predicted vs observed log₂ ratio",
    )
    fig.add_shape(
        type="line",
        x0=low,
        y0=low,
        x1=high,
        y1=high,
        line=dict(dash="dash", color="#a0a0a0", width=2),
    )
    fig.update_xaxes(range=[low, high], title="Observed log₂ ratio", constrain="domain")
    fig.update_yaxes(
        range=[low, high],
        scaleanchor="x",
        scaleratio=1,
        title="Predicted log₂ ratio",
        constrain="domain",
    )
    fig.update_layout(height=620)
    st.plotly_chart(fig, use_container_width=True)
    dist = (
        z[["actual", "prediction"]]
        .rename(columns={"actual": "Observed", "prediction": "Predicted"})
        .melt(var_name="Series", value_name="Log₂ ratio")
    )
    st.plotly_chart(
        px.histogram(
            dist,
            x="Log₂ ratio",
            color="Series",
            barmode="overlay",
            opacity=0.65,
            nbins=35,
            title="Observed vs predicted distribution",
        ),
        use_container_width=True,
    )
    if z.prediction.nunique() > 1:
        zz = z.assign(bin=pd.qcut(z.prediction, 5, duplicates="drop"))
        cal = (
            zz.groupby("bin", observed=True)
            .agg(
                mean_prediction=("prediction", "mean"),
                mean_actual=("actual", "mean"),
                n=("actual", "size"),
            )
            .reset_index(drop=True)
        )
        cal["rank_group"] = np.arange(1, len(cal) + 1)
        fig = px.line(
            cal,
            x="rank_group",
            y=["mean_prediction", "mean_actual"],
            markers=True,
            title="Calibration by predicted-performance group",
        )
        fig.update_xaxes(title="Predicted score group (low to high)")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(cal, hide_index=True)
    st.subheader("What did we learn?")
    st.markdown(
        "The refined metadata model explains more variation than the initial model. Adding same-snapshot likes and comments yields the strongest fit to observed cumulative performance."
    )
    with st.expander("Feature importance from the earlier metadata ensemble"):
        st.plotly_chart(
            px.bar(
                read("grouped_importance.csv"),
                x="mae_increase",
                y="feature_group",
                orientation="h",
                title="Grouped permutation importance • earlier metadata benchmark",
            ),
            use_container_width=True,
        )
elif page == "Breakout prioritization":
    st.header("Find candidates for deeper creative review")
    st.dataframe(read("breakout_metrics.csv"), hide_index=True)
    budget = read("review_budget.csv")
    st.plotly_chart(
        px.line(
            budget,
            x="review_fraction",
            y="recall",
            markers=True,
            title="Breakouts captured vs review effort",
        ),
        use_container_width=True,
    )
    st.dataframe(budget, hide_index=True)
    n = st.slider("Review budget (videos)", 1, len(pp), 36)
    ranked = pp.sort_values("probability", ascending=False).head(n)
    a, c, e = st.columns(3)
    a.metric(
        "Actual breakouts",
        (
            int(ranked.actual_y.sum())
            if "actual_y" in ranked
            else int((ranked.actual_ratio >= 2).sum())
        ),
    )
    c.metric("Review share", f"{n/len(pp):.1%}")
    e.metric("Overall breakout rate", f"{b.actual.mean():.1%}")
    st.dataframe(
        ranked[["channel_title", "title", "probability", "actual_ratio"]],
        hide_index=True,
    )
    st.download_button(
        "Export review queue",
        ranked[
            ["video_id", "channel_title", "title", "probability", "actual_ratio"]
        ].to_csv(index=False),
        "review_queue.csv",
    )
elif page == "Scenario lab":
    st.header("Compare two hypothetical metadata configurations")
    channel = st.selectbox("Channel", sorted(d.channel_title.unique()))
    z = d[d.channel_title.eq(channel)].reset_index(drop=True)
    ix = st.selectbox(
        "Reference video", range(len(z)), format_func=lambda i: z.title.iloc[i]
    )
    row = z.iloc[[ix]].copy()
    edit = row.copy()
    title = st.text_input("Alternative title", row.title.iloc[0])
    duration = st.number_input(
        "Alternative duration (minutes)",
        min_value=3.0,
        max_value=max(300.0, float(row.duration_minutes.iloc[0])),
        value=float(row.duration_minutes.iloc[0]),
    )
    age = st.slider("Common snapshot age (days)", 90, 730, 180)
    desc = st.text_area(
        "Alternative description", str(row.description.fillna("").iloc[0]), height=150
    )
    row["video_age_days"] = age
    edit["video_age_days"] = age
    edit["title"] = title
    edit["duration_minutes"] = duration
    edit["description"] = desc
    result = score_scenarios(pd.concat([row, edit], ignore_index=True), *models())
    result.insert(0, "scenario", ["Reference", "Alternative"])
    st.dataframe(result, hide_index=True)
    st.metric(
        "Change in estimated ratio",
        f"{result.estimated_ratio.iloc[1]-result.estimated_ratio.iloc[0]:+.2f}×",
    )
    st.caption(
        "Approximate ranges from validation residuals; changes represent model sensitivity."
    )
else:
    st.header("Methodology")
    st.markdown(
        """
### Data collection and preparation
YouTube Data API snapshot: September 10, 2026. The dataset contains 3,998 eligible videos across 34 channels, with a balanced descriptive sample of 1,730 videos. Eligible videos are 90–730 days old and at least three minutes long.

### Performance measure
Outperformance ratio = video views ÷ channel median views. Regression uses the base-two logarithm of this ratio. Breakouts are videos with a ratio of at least 2×.

### Reference definitions and evaluation
The original snapshot reference uses the full eligible channel library, including test-period videos. The training-only reference uses earlier training videos. Models are evaluated on a chronological split within each channel, with 289 validation videos and 352 reused holdout videos. Historical counts and metadata come from one cumulative snapshot rather than historical upload-time records.

### Three modeling stages
- **Initial random forest:** numerical and categorical video metadata.
- **Refined metadata ensemble:** expanded training library, creator-specific text, temporal features, ridge regression and boosted trees.
- **Engagement estimator (post-publication):** metadata plus likes and comments measured in the same snapshot as views.

### Analysis and business tools
Content patterns use descriptive group medians and channel-bootstrap intervals. Breakout prioritization ranks videos by classifier scores. Scenario Lab compares hypothetical metadata configurations using the refined metadata model and approximate validation-residual ranges.

### Available data
The public dataset contains titles, descriptions, tags, publication times, durations, cumulative views, likes and comments. Impressions, click-through rates, audience retention and longitudinal outcome snapshots are outside the collected dataset.
"""
    )
    st.subheader("Chronological split manifest")
    st.dataframe(read("split_manifest.csv"), hide_index=True)
