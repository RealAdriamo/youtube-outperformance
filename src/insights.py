"""Held-out diagnostics and descriptive content strategy tables."""

import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import mean_absolute_error
from advanced import ROOT, OUT, prepare, transform, predict, cols, split


def main():
    data = pd.read_csv(ROOT / "data/processed/videos_features.csv")
    full = pd.read_csv(ROOT / "data/processed/videos_eligible.csv")
    p = pd.read_csv(OUT / "training_only_predictions.csv")
    b = pd.read_csv(OUT / "breakout_predictions.csv")
    rank = b.sort_values("probability", ascending=False).reset_index(drop=True)
    rate = rank.actual.mean()
    rows = []
    for frac in [0.05, 0.10, 0.20, 0.30, 0.50, 1.0]:
        n = int(np.ceil(len(rank) * frac))
        k = rank.iloc[:n]
        precision = k.actual.mean()
        rows.append(
            dict(
                review_fraction=frac,
                review_count=n,
                breakouts_found=int(k.actual.sum()),
                precision=precision,
                recall=k.actual.sum() / rank.actual.sum(),
                lift=precision / rate,
            )
        )
    pd.DataFrame(rows).to_csv(OUT / "review_budget.csv", index=False)
    d = data.copy()
    d["duration_band"] = pd.cut(
        d.duration_minutes,
        [0, 5, 10, 20, 40, 80, np.inf],
        labels=["3–5", "5–10", "10–20", "20–40", "40–80", "80+"],
        include_lowest=True,
    )
    d["title_band"] = pd.cut(
        d.title_characters,
        [0, 30, 50, 70, 1000],
        labels=["≤30", "31–50", "51–70", "71+"],
        include_lowest=True,
    )
    rows = []
    rng = np.random.default_rng(42)
    for feature in [
        "sample_group",
        "duration_band",
        "title_band",
        "upload_weekday",
        "title_has_question",
        "title_has_exclamation",
        "title_has_number",
    ]:
        for level, g in d.groupby(feature, observed=True):
            # cluster bootstrap median using channel-resampling (conditional on observed groups)
            groups = [
                h.outperformance_ratio.to_numpy() for _, h in g.groupby("channel_id")
            ]
            med = []
            for _ in range(350):
                med.append(
                    np.median(
                        np.concatenate(
                            [
                                groups[i]
                                for i in rng.integers(len(groups), size=len(groups))
                            ]
                        )
                    )
                )
            rows.append(
                dict(
                    feature=feature,
                    level=str(level),
                    n=len(g),
                    channels=len(groups),
                    median_ratio=g.outperformance_ratio.median(),
                    breakout_rate=g.breakout.mean(),
                    median_low=np.quantile(med, 0.025),
                    median_high=np.quantile(med, 0.975),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "content_patterns.csv", index=False)
    bundle = joblib.load(OUT / "training_only_model.joblib")
    test = transform(
        prepare(data[data.video_id.isin(p.video_id)].copy()), bundle["refs"]
    )
    base = np.mean(
        [
            predict(k.split(" | ")[1], bundle["models"][k], test)
            for k in bundle["components"]
        ],
        axis=0,
    )
    mae = mean_absolute_error(test.strict_target, base)
    groups = {
        "Title wording": [
            "title_text",
            "title_characters",
            "title_words",
            "title_has_question",
            "title_has_exclamation",
            "title_has_number",
            "title_uppercase_ratio",
            "title_unique_ratio",
            "title_digits",
            "title_punctuation",
            "title_non_ascii",
            "title_has_colon",
            "title_has_currency",
            "title_has_first_person",
            "title_has_superlative",
            "title_length_vs_channel",
        ],
        "Duration": ["log_duration", "duration_vs_channel"],
        "Publishing schedule": [
            "upload_weekday",
            "upload_hour_sin",
            "upload_hour_cos",
            "upload_month_sin",
            "upload_month_cos",
        ],
        "Description and tags": [
            "description_text",
            "log_description_length",
            "description_links",
            "description_has_chapters",
            "tag_count",
            "tag_count_vs_channel",
        ],
        "Snapshot age": ["video_age_days"],
        "Channel and category": ["channel_id", "sample_group", "category_id"],
    }
    rows = []
    for name, features in groups.items():
        changes = []
        for _ in range(10):
            z = test.copy()
            z[features] = test[features].iloc[rng.permutation(len(test))].to_numpy()
            pr = np.mean(
                [
                    predict(k.split(" | ")[1], bundle["models"][k], z)
                    for k in bundle["components"]
                ],
                axis=0,
            )
            changes.append(mean_absolute_error(test.strict_target, pr) - mae)
        rows.append(
            dict(feature_group=name, mae_increase=np.mean(changes), std=np.std(changes))
        )
    pd.DataFrame(rows).sort_values("mae_increase", ascending=False).to_csv(
        OUT / "grouped_importance.csv", index=False
    )
    print("Diagnostics generated.")


if __name__ == "__main__":
    main()
