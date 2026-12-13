"""Score hypothetical edits using saved metadata models, without API calls."""

import sys
import joblib
import numpy as np
import pandas as pd
from advanced import ROOT, OUT, prepare, transform, predict_bundle, cols
from temporal_upgrade import predict_temporal


def score_scenarios(rows, regression=None, classifier=None, refined=None):
    regression = regression or joblib.load(OUT / "training_only_model.joblib")
    classifier = classifier or joblib.load(OUT / "breakout_model.joblib")
    x = rows.copy()
    # Outcomes are deliberately erased; the feature pipeline expects these columns.
    x["view_count"] = 1
    x["like_count"] = np.nan
    x["comment_count"] = np.nan
    if (
        not x.video_age_days.between(90, 730).all()
        or not x.duration_minutes.ge(3).all()
    ):
        raise ValueError(
            "Supported snapshot age: 90–730 days; duration: at least 3 minutes."
        )
    refined = (
        refined
        if refined is not None
        else (
            joblib.load(OUT / "temporal_model.joblib")
            if (OUT / "temporal_model.joblib").exists()
            else None
        )
    )
    p = (
        predict_temporal(refined, x, regression)
        if refined is not None
        else predict_bundle(regression, x)
    )
    z = transform(prepare(x), classifier["refs"])
    prob = classifier["model"].predict_proba(z[cols("Breakout boosted trees")])[:, 1]
    q = (refined or regression)["interval_q"]
    return pd.DataFrame(
        {
            "title": x.title.to_numpy(),
            "duration_minutes": x.duration_minutes.to_numpy(),
            "snapshot_age_days": x.video_age_days.to_numpy(),
            "estimated_ratio": 2**p,
            "approx_lower": 2 ** (p - q),
            "approx_upper": 2 ** (p + q),
            "breakout_score": prob,
        }
    )


if __name__ == "__main__":
    d = pd.read_csv(ROOT / "data/processed/videos_features.csv")
    x = d.iloc[[0, 0]].copy()
    x.iloc[1, x.columns.get_loc("title")] = (
        "The Future of Technology: What Happens Next?"
    )
    print(score_scenarios(x).to_string(index=False))
