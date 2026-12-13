"""Separate same-snapshot estimation benchmark; likes/comments are NOT upload-time features."""

from advanced import *
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score


def features(tr, q):
    # Use historic channel medians for engagement scale, no query-view information.
    r = tr.groupby("channel_id")[["log_likes", "log_comments"]].median()
    z = q.copy()
    a = r.reindex(z.channel_id).set_axis(z.index)
    for c in ["log_likes", "log_comments"]:
        z[c + "_relative"] = z[c] - a[c]
        z.loc[z[c] < 0, c + "_relative"] = np.nan
        z.loc[z[c] < 0, c] = np.nan
    z["log_age"] = np.log(z.video_age_days)
    z["log_baseline"] = np.log(z.baseline_views)
    return z


F = NUM + [
    "log_age",
    "log_baseline",
    "log_likes",
    "log_comments",
    "log_likes_relative",
    "log_comments_relative",
    "likes_missing",
    "comments_missing",
]


def candidate(tr, q):
    a = features(tr, tr)
    b = features(tr, q)
    ps = {}
    models = {}
    for alpha in [1, 10, 40, 100]:
        m = make_pipeline(
            ColumnTransformer(
                [
                    (
                        "num",
                        make_pipeline(
                            SimpleImputer(strategy="median"), StandardScaler()
                        ),
                        F,
                    ),
                    ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
                ]
            ),
            Ridge(alpha=alpha, solver="lsqr"),
        )
        m.fit(a[F + CAT], tr.strict_target)
        ps[f"Engagement ridge {alpha}"] = m.predict(b[F + CAT])
        models[f"Engagement ridge {alpha}"] = m
    for depth in [4, 6]:
        m = CatBoostRegressor(
            iterations=450,
            depth=depth,
            learning_rate=0.05,
            l2_leaf_reg=5,
            random_seed=42,
            verbose=False,
            thread_count=3,
            allow_writing_files=False,
            cat_features=CAT,
        )
        m.fit(a[F + CAT], tr.strict_target)
        ps[f"Engagement trees depth {depth}"] = m.predict(b[F + CAT])
        models[f"Engagement trees depth {depth}"] = m
    ps["Incumbent engagement trees"] = predict(
        "Engagement nowcast", fit("Engagement nowcast", tr, "strict_target"), q
    )
    return ps


def main():
    s = prepare(pd.read_csv(ROOT / "data/processed/videos_features.csv"))
    f = prepare(pd.read_csv(ROOT / "data/processed/videos_eligible.csv"))
    a, b, c, e, f, ab, _ = split(s, f)
    r = reference(e)
    r2 = reference(f)
    tr = transform(e, r)
    v = transform(b, r)
    tr2 = transform(f, r2)
    t = transform(c, r2)
    vp = candidate(tr, v)
    val = pd.DataFrame(
        [dict(model=k, **metrics(v.strict_target, p)) for k, p in vp.items()]
    ).sort_values("r2", ascending=False)
    winner = val.model.iloc[0]
    val.to_csv(OUT / "engagement_upgrade_validation.csv", index=False)
    print(val.to_string(index=False), flush=True)
    tp = candidate(tr2, t)
    results = pd.DataFrame(
        [
            dict(
                model=k,
                selected=k == winner,
                **metrics(t.strict_target, p),
                prediction_std=np.std(p, ddof=1),
            )
            for k, p in tp.items()
        ]
    ).sort_values("r2", ascending=False)
    results.to_csv(OUT / "engagement_upgrade_test.csv", index=False)
    print(results.to_string(index=False), flush=True)
    pd.DataFrame({"video_id": t.video_id, "actual": t.strict_target, **tp}).to_csv(
        OUT / "engagement_upgrade_predictions.csv", index=False
    )


if __name__ == "__main__":
    main()
