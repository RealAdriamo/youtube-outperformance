"""Creator-specific text and temporal regression, selected on validation R²."""

from advanced import *
from scipy import sparse
from scipy.stats import spearmanr


def design(tr, q):
    z = pd.concat([tr, q], ignore_index=True)
    n = len(tr)
    y = tr.strict_target.to_numpy()
    w = 1 / np.sqrt(tr.channel_id.map(tr.channel_id.value_counts()).to_numpy())
    w /= w.mean()
    x = z[NUM].drop(columns="video_age_days").copy()
    x["log_age"] = np.log(z.video_age_days)
    x["age_squared"] = x.log_age**2
    for col in ["log_duration", "title_words", "log_description_length", "tag_count"]:
        g = tr.groupby("channel_id")[col].agg(["median", "std"])
        x[col + "_local"] = (z[col] - z.channel_id.map(g["median"])) / z.channel_id.map(
            g["std"]
        ).fillna(1).clip(lower=0.2)
    c = OneHotEncoder(handle_unknown="ignore").fit(tr[CAT]).transform(z[CAT])
    ce = (
        OneHotEncoder(handle_unknown="ignore")
        .fit(tr[["channel_id"]])
        .transform(z[["channel_id"]])
    )
    xn = np.clip(StandardScaler().fit(x.iloc[:n]).transform(x), -6, 6)
    inter = sparse.hstack(
        [
            ce.multiply(xn[:, i, None])
            for i in [
                list(x.columns).index(k)
                for k in [
                    "log_age",
                    "age_squared",
                    "log_duration",
                    "title_words",
                    "log_description_length",
                ]
            ]
        ],
        format="csr",
    )
    blocks = []
    for col, an, ng, weight in [
        ("title", "word", (1, 2), 1.0),
        ("title", "char_wb", (3, 5), 0.7),
        ("description", "word", (1, 2), 0.7),
        ("tags", "word", (1, 2), 0.6),
    ]:
        raw = z[col].fillna("").astype(str).str.slice(0, 2500).replace("", "empty")
        v = TfidfVectorizer(
            analyzer=an,
            ngram_range=ng,
            min_df=2,
            max_features=16000,
            sublinear_tf=True,
            dtype=np.float32,
        ).fit(raw.iloc[:n])
        t = v.transform(raw)
        blocks.append(t * weight)
        if col == "title" and an == "word":
            co = t.tocoo()
            ids = pd.Categorical(
                z.channel_id, categories=sorted(tr.channel_id.unique())
            ).codes.astype(np.int32)
            cc = co.col + ids[co.row] * t.shape[1]
            local = sparse.csr_matrix(
                (co.data, (co.row, cc)),
                shape=(len(z), t.shape[1] * tr.channel_id.nunique()),
            )
    base = sparse.hstack(
        [sparse.csr_matrix(xn * 0.2), c * 0.5, inter * 0.25, *blocks], format="csr"
    )
    return base, local, n


def candidates(tr, q, save=None):
    base, local, n = design(tr, q)
    y = tr.strict_target.to_numpy()
    w = 1 / np.sqrt(tr.channel_id.map(tr.channel_id.value_counts()).to_numpy())
    w /= w.mean()
    ps = {}
    for l in [0.0, 1.0]:
        X = sparse.hstack([base, local * l], format="csr") if l else base
        for alpha in [2, 8, 24]:
            m = Ridge(alpha=alpha, solver="lsqr").fit(X[:n], y, sample_weight=w)
            key = f"Creator text ridge local={l} alpha={alpha}"
            ps[key] = m.predict(X[n:])
            if save is not None:
                save[key] = (m, l)
    return ps


def add_blends(ps, inc):
    ps["Incumbent ensemble"] = inc
    for k in list(ps):
        if k != "Incumbent ensemble":
            ps[k + " + incumbent"] = 0.5 * (ps[k] + inc)
    return ps


def table(y, ps):
    return pd.DataFrame(
        [
            dict(
                model=k,
                **metrics(y, p),
                prediction_std=np.std(p, ddof=1),
                spearman=spearmanr(y, p).statistic,
            )
            for k, p in ps.items()
        ]
    ).sort_values("r2", ascending=False)


def main():
    sample = prepare(pd.read_csv(ROOT / "data/processed/videos_features.csv"))
    full = prepare(pd.read_csv(ROOT / "data/processed/videos_eligible.csv"))
    a, b, c, e, f, ab, _ = split(sample, full)
    r = reference(e)
    r2 = reference(f)
    tr = transform(e, r)
    v = transform(b, r)
    tr2 = transform(f, r2)
    t = transform(c, r2)
    print("Validation", flush=True)
    old = joblib.load(OUT / "training_only_model.joblib")
    p = []
    for k in old["components"]:
        scope, name = k.split(" | ")
        p.append(
            predict(
                name,
                fit(
                    name, transform(e if scope == "expanded" else a, r), "strict_target"
                ),
                v,
            )
        )
    vp = add_blends(candidates(tr, v), np.mean(p, axis=0))
    val = table(v.strict_target, vp)
    val.to_csv(OUT / "temporal_validation_metrics.csv", index=False)
    winner = val.model.iloc[0]
    print(val.to_string(index=False), flush=True)
    print("Selected:", winner, flush=True)
    print("Refit", flush=True)
    inc = (
        pd.read_csv(OUT / "training_only_predictions.csv")
        .set_index("video_id")
        .loc[t.video_id, "prediction"]
        .to_numpy()
    )
    saved = {}
    tp = add_blends(candidates(tr2, t, saved), inc)
    result = table(t.strict_target, tp)
    result["selected"] = result.model.eq(winner)
    result.to_csv(OUT / "temporal_test_metrics.csv", index=False)
    pd.DataFrame({"video_id": t.video_id, "actual": t.strict_target, **tp}).to_csv(
        OUT / "temporal_all_predictions.csv", index=False
    )
    print(result.to_string(index=False), flush=True)
    # Select only from validation; the holdout is never used to fit or choose parameters.
    source = winner.removesuffix(" + incumbent")
    q = float(np.quantile(np.abs(v.strict_target.to_numpy() - vp[winner]), 0.8))
    model, local = saved.get(source, (None, 0.0))
    joblib.dump(
        dict(winner=winner, model=model, local=local, train=tr2, refs=r2, interval_q=q),
        OUT / "temporal_model.joblib",
        compress=3,
    )
    pred = tp[winner]
    pd.DataFrame(
        {
            "video_id": t.video_id,
            "actual": t.strict_target,
            "prediction": pred,
            "actual_ratio": 2**t.strict_target,
            "predicted_ratio": 2**pred,
            "lower_ratio": 2 ** (pred - q),
            "upper_ratio": 2 ** (pred + q),
        }
    ).to_csv(OUT / "temporal_selected_predictions.csv", index=False)


def predict_temporal(bundle, raw, incumbent):
    # Rebuild training-fitted text vocabulary/scaling from frozen training metadata.
    query = transform(prepare(raw), bundle["refs"])
    name = bundle["winner"]
    inc = predict_bundle(incumbent, raw)
    if name == "Incumbent ensemble":
        return inc
    base, local, n = design(bundle["train"], query)
    l = bundle["local"]
    X = sparse.hstack([base, local * l], format="csr") if l else base
    p = bundle["model"].predict(X[n:])
    return 0.5 * (p + inc) if name.endswith(" + incumbent") else p


if __name__ == "__main__":
    main()
