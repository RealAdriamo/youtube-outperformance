"""Additional metadata benchmark: historical similarity and regularized calibration.
Run python src/regression_upgrade.py after advanced.py. Selection uses validation only.
Historical labels are from a single snapshot, not historical as-of-publish measurements.
"""

from advanced import *
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import KFold
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from scipy.stats import spearmanr


def similarity_features(train, query, target, exclude_self=False):
    """Build neighbor summaries from reference rows only; exclude own ID."""
    train = train.reset_index(drop=True)
    query = query.reset_index(drop=True)
    y = train[target].to_numpy()
    same = query.channel_id.to_numpy()[:, None] == train.channel_id.to_numpy()[None, :]
    valid = (
        query.video_id.to_numpy()[:, None] != train.video_id.to_numpy()[None, :]
        if exclude_self
        else np.ones(same.shape, dtype=bool)
    )
    sims = []
    for col, analyzer, ngram in [
        ("title_text", "word", (1, 2)),
        ("title_text", "char_wb", (3, 5)),
        ("description_text", "word", (1, 2)),
    ]:
        v = TfidfVectorizer(
            analyzer=analyzer,
            ngram_range=ngram,
            min_df=2,
            sublinear_tf=True,
            max_features=20000,
        )
        x = v.fit_transform(train[col])
        z = v.transform(query[col])
        sims.append(cosine_similarity(z, x).astype("float32"))
    age = np.abs(
        np.log(query.video_age_days.to_numpy()[:, None])
        - np.log(train.video_age_days.to_numpy()[None, :])
    )
    dur = np.abs(
        query.log_duration.to_numpy()[:, None] - train.log_duration.to_numpy()[None, :]
    )
    combined = 0.45 * sims[0] + 0.35 * sims[1] + 0.20 * sims[2]
    features = {}
    for label, sim, mask in [
        ("title", 0.5 * sims[0] + 0.5 * sims[1], same),
        ("description", sims[2], same),
        ("mixed", combined, same),
        ("global", combined, np.ones(same.shape, dtype=bool)),
        ("duration_age", np.exp(-dur - age), same),
        ("recent", np.exp(-age), same),
    ]:
        scores = np.where(mask & valid, sim, -1)
        for k in (3, 8, 20):
            ix = np.argpartition(scores, -k, axis=1)[:, -k:]
            sc = np.take_along_axis(scores, ix, axis=1)
            yy = y[ix]
            w = np.where(sc >= 0, (np.maximum(sc, 0) + 0.03) ** 2, 0)
            sw = w.sum(axis=1)
            features[f"{label}_{k}_mean"] = np.divide(
                (w * yy).sum(axis=1), sw, out=np.zeros(len(query)), where=sw > 0
            )
            features[f"{label}_{k}_maxsim"] = sc.max(axis=1)
    return pd.DataFrame(features, index=query.index)


def design(tr, q, target):
    # Five-fold cross-fitting ensures every training feature is constructed without its own target.
    rows = []
    for ix, jx in KFold(5, shuffle=True, random_state=42).split(tr):
        z = similarity_features(tr.iloc[ix], tr.iloc[jx], target)
        z.index = jx
        rows.append(z)
    a = pd.concat(rows).sort_index()
    b = similarity_features(tr, q, target)

    def add(x, z):
        x = x.reset_index(drop=True)
        z = z.reset_index(drop=True)
        return pd.concat(
            [
                x[NUM + CAT],
                pd.DataFrame(
                    {
                        "log_age": np.log(x.video_age_days),
                        "age_duration": np.log(x.video_age_days) * x.log_duration,
                    }
                ),
                z,
            ],
            axis=1,
        )

    return add(tr, a), add(q, b)


def fit_candidates(tr, q, target):
    x, z = design(tr, q, target)
    y = tr[target].to_numpy()
    w = 1 / np.sqrt(tr.channel_id.map(tr.channel_id.value_counts()).to_numpy())
    w /= w.mean()
    names = list(x.columns)
    nums = [c for c in names if c not in CAT]
    models = {}
    predictions = {}
    for label, depth, it, l2 in [
        ("Historical similarity trees", 4, 450, 5),
        ("Historical similarity trees deep", 6, 450, 5),
        ("Historical similarity trees flexible", 5, 650, 2),
    ]:
        m = CatBoostRegressor(
            iterations=it,
            depth=depth,
            learning_rate=0.035,
            l2_leaf_reg=l2,
            random_seed=42,
            thread_count=3,
            verbose=False,
            allow_writing_files=False,
            cat_features=CAT,
        )
        m.fit(x, y, sample_weight=w)
        models[label] = m
        predictions[label] = m.predict(z)
    for alpha in (20, 100):
        m = make_pipeline(
            ColumnTransformer(
                [
                    ("num", StandardScaler(), nums),
                    ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
                ]
            ),
            Ridge(alpha=alpha, solver="lsqr"),
        )
        m.fit(x, y, ridge__sample_weight=w)
        label = f"Historical similarity ridge {alpha}"
        models[label] = m
        predictions[label] = m.predict(z)
    return models, predictions, names


def main():
    sample = prepare(pd.read_csv(ROOT / "data/processed/videos_features.csv"))
    full = prepare(pd.read_csv(ROOT / "data/processed/videos_eligible.csv"))
    a, b, c, e, f, ab, _ = split(sample, full)
    refs = reference(e)
    tr = transform(e, refs)
    v = transform(b, refs)
    target = "strict_target"
    refs2 = reference(f)
    tr2 = transform(f, refs2)
    t = transform(c, refs2)
    print("Validation similarity models", flush=True)
    vm, vp, names = fit_candidates(tr, v, target)
    # Reproduce incumbent validation predictions, selecting the same components using existing validation results.
    old = joblib.load(OUT / "training_only_model.joblib")
    base = []
    for key in old["components"]:
        scope, name = key.split(" | ")
        m = fit(name, transform(e if scope == "expanded" else a, refs), target)
        base.append(predict(name, m, v))
    vp["Incumbent ensemble"] = np.mean(base, axis=0)
    for k in list(vm):
        vp[k + " + incumbent"] = 0.5 * (vp[k] + vp["Incumbent ensemble"])
    # Fit a regularized linear recalibration only on validation. Select via 5-fold out-of-fold validation predictions.
    # Keep the incumbent available, so increased variance alone cannot win.
    y = v[target].to_numpy()
    raw_keys = list(vp)
    calibrations = {}
    for k in raw_keys:
        p = vp[k]
        oof = np.empty(len(y))
        for ix, jx in KFold(5, shuffle=True, random_state=42).split(y):
            m = Ridge(alpha=5).fit(p[ix, None], y[ix])
            oof[jx] = m.predict(p[jx, None])
        m = Ridge(alpha=5).fit(p[:, None], y)
        calibrations[k + " (calibrated)"] = (k, float(m.intercept_), float(m.coef_[0]))
        vp[k + " (calibrated)"] = oof
    val = pd.DataFrame(
        [
            dict(model=k, **metrics(y, p), prediction_std=np.std(p, ddof=1))
            for k, p in vp.items()
        ]
    ).sort_values("r2", ascending=False)
    val.to_csv(OUT / "similarity_validation_metrics.csv", index=False)
    winner = val.model.iloc[0]
    print(val.to_string(index=False), flush=True)
    print("Selected:", winner, flush=True)
    print("Refitting similarity models", flush=True)
    tm, tp, names = fit_candidates(tr2, t, target)
    tp["Incumbent ensemble"] = predict_bundle(old, c)
    # same saved benchmark
    for k in tm:
        tp[k + " + incumbent"] = 0.5 * (tp[k] + tp["Incumbent ensemble"])
    for k, (source, intercept, slope) in calibrations.items():
        tp[k] = intercept + slope * tp[source]
    results = pd.DataFrame(
        [
            dict(
                model=k,
                selected=k == winner,
                **metrics(t[target], p),
                prediction_std=np.std(p, ddof=1),
                spearman=spearmanr(t[target], p).statistic,
            )
            for k, p in tp.items()
        ]
    ).sort_values("r2", ascending=False)
    results.to_csv(OUT / "similarity_test_metrics.csv", index=False)
    print(results.to_string(index=False), flush=True)
    pd.DataFrame({"video_id": t.video_id, "actual": t[target], **tp}).to_csv(
        OUT / "similarity_all_predictions.csv", index=False
    )
    # Store only models needed for reproducible candidate inference, plus reference training metadata.
    bundle = dict(
        winner=winner,
        models=tm,
        refs=refs2,
        train=tr2,
        calibrations=calibrations,
        columns=names,
        incumbent=old,
        interval_q=float(np.quantile(abs(y - vp[winner]), 0.8)),
    )
    joblib.dump(bundle, OUT / "similarity_model.joblib", compress=3)
    print("Actual std", t[target].std(), flush=True)


def predict_similarity(bundle, raw):
    tr = bundle["train"]
    q = transform(prepare(raw), bundle["refs"])
    z = similarity_features(tr, q, "strict_target")
    q = q.reset_index(drop=True)
    x = pd.concat(
        [
            q[NUM + CAT],
            pd.DataFrame(
                {
                    "log_age": np.log(q.video_age_days),
                    "age_duration": np.log(q.video_age_days) * q.log_duration,
                }
            ),
            z,
        ],
        axis=1,
    )[bundle["columns"]]
    key = bundle["winner"]
    cal = bundle["calibrations"].get(key)
    key = cal[0] if cal else key
    if key == "Incumbent ensemble":
        p = predict_bundle(bundle["incumbent"], raw)
    elif key.endswith(" + incumbent"):
        p = 0.5 * (
            bundle["models"][key.removesuffix(" + incumbent")].predict(x)
            + predict_bundle(bundle["incumbent"], raw)
        )
    else:
        p = bundle["models"][key].predict(x)
    return cal[1] + cal[2] * p if cal else p


if __name__ == "__main__":
    main()
