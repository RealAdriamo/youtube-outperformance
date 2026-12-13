"""Training-only latent topic embeddings and earlier-upload similarity.
Snapshot historical outcomes are retrospective, not as-of-publication observations.
"""

from advanced import *
from temporal_upgrade import candidates, table, predict_temporal
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits


def texts(d):
    return [
        d.title.fillna("").astype(str).replace("", "empty"),
        d.description.fillna("")
        .astype(str)
        .str.replace(r"https?://\S+", " ", regex=True)
        .str.slice(0, 1800)
        .replace("", "empty"),
        d.tags.fillna("").astype(str).replace("", "empty"),
    ]


def encfit(tr):
    enc = []
    for t in texts(tr):
        v = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            max_features=16000,
            sublinear_tf=True,
            stop_words="english",
            dtype=np.float32,
        )
        x = v.fit_transform(t)
        s = TruncatedSVD(
            n_components=min(48, x.shape[1] - 1), n_iter=4, random_state=42
        ).fit(x)
        enc.append((v, s))
    return enc


def embed(enc, d):
    return [
        normalize(s.transform(v.transform(t))).astype("float32")
        for (v, s), t in zip(enc, texts(d))
    ]


def design(enc, tr, q):
    et = embed(enc, tr)
    eq = embed(enc, q)
    x = q[NUM + CAT].reset_index(drop=True).copy()
    x["log_age"] = np.log(q.video_age_days.to_numpy())
    x["age_squared"] = x.log_age**2
    for j, v in enumerate(eq):
        x = pd.concat(
            [x, pd.DataFrame(v, columns=[f"topic_{j}_{i}" for i in range(v.shape[1])])],
            axis=1,
        )
    td = tr.published_at.to_numpy(dtype="datetime64[ns]")
    qd = q.published_at.to_numpy(dtype="datetime64[ns]")
    days = (qd[:, None] - td[None, :]) / np.timedelta64(1, "D")
    same = q.channel_id.to_numpy()[:, None] == tr.channel_id.to_numpy()[None, :]
    prior = (days > 0) & (
        q.video_id.to_numpy()[:, None] != tr.video_id.to_numpy()[None, :]
    )
    local = prior & same
    sy = tr.strict_target.to_numpy()
    sim = [a @ b.T for a, b in zip(eq, et)]
    mix = 0.55 * sim[0] + 0.30 * sim[1] + 0.15 * sim[2]
    d = {"prior_count": np.log1p(local.sum(axis=1))}
    for name, sc, valid in [
        ("title", sim[0], local),
        ("description", sim[1], local),
        ("mixed", mix, local),
        ("global", mix, prior),
        ("recent", np.exp(-np.maximum(days, 0) / 90), local),
    ]:
        scores = np.where(valid, sc, -2.0)
        for k in (3, 10, 25):
            k = min(k, len(tr))
            ix = np.argpartition(scores, -k, axis=1)[:, -k:]
            ss = np.take_along_axis(scores, ix, axis=1)
            yy = sy[ix]
            ok = ss > -1.5
            w = np.where(ok, (np.maximum(ss, 0) + 0.05) ** 2, 0)
            sw = w.sum(axis=1)
            mu = np.divide((w * yy).sum(axis=1), sw, out=np.zeros(len(q)), where=sw > 0)
            d[f"{name}_{k}_mean"] = mu
            d[f"{name}_{k}_sim"] = np.where(ok.any(axis=1), ss.max(axis=1), 0)
            d[f"{name}_{k}_sd"] = np.sqrt(
                np.divide(
                    (w * (yy - mu[:, None]) ** 2).sum(axis=1),
                    sw,
                    out=np.zeros(len(q)),
                    where=sw > 0,
                )
            )
    for k in (30, 90, 180):
        d[f"uploads_{k}"] = np.log1p((local & (days <= k)).sum(axis=1))
    return pd.concat([x, pd.DataFrame(d)], axis=1)


def train_models(tr, q):
    enc = encfit(tr)
    x = design(enc, tr, tr)
    z = design(enc, tr, q)
    y = tr.strict_target.to_numpy()
    w = 1 / np.sqrt(tr.channel_id.map(tr.channel_id.value_counts()).to_numpy())
    w /= w.mean()
    mods = {}
    ps = {}
    for name, depth, it in [
        ("Topic history trees", 4, 250),
        ("Topic history deep trees", 6, 250),
    ]:
        m = CatBoostRegressor(
            iterations=it,
            depth=depth,
            learning_rate=0.035,
            l2_leaf_reg=8,
            random_seed=42,
            thread_count=4,
            verbose=False,
            allow_writing_files=False,
            cat_features=CAT,
        )
        m.fit(x, y, sample_weight=w)
        mods[name] = m
        ps[name] = m.predict(z)
    nums = [c for c in x if c not in CAT]
    for alpha in (40, 150):
        name = f"Topic history ridge {alpha}"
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
        mods[name] = m
        ps[name] = m.predict(z)
    return enc, mods, ps


def blends(ps, inc):
    ps = dict(ps)
    ps["Creator-specific incumbent"] = inc
    for k in list(ps):
        if k != "Creator-specific incumbent":
            for w in (0.25, 0.5, 0.75):
                ps[f"{k} blend {w}"] = w * ps[k] + (1 - w) * inc
    return ps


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
    old = joblib.load(OUT / "training_only_model.joblib")
    temporal = joblib.load(OUT / "temporal_model.joblib")
    p = []
    print("Reproducing incumbent validation", flush=True)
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
    inc = np.mean(p, axis=0)
    win = temporal["winner"]
    src = win.removesuffix(" + incumbent")
    vp0 = candidates(tr, v)
    inc = (
        inc
        if win == "Incumbent ensemble"
        else (0.5 * (vp0[src] + inc) if win.endswith(" + incumbent") else vp0[src])
    )
    print("Training topic/history validation", flush=True)
    _, _, vp = train_models(tr, v)
    vp = blends(vp, inc)
    val = table(v.strict_target, vp)
    val.to_csv(OUT / "semantic_validation_metrics.csv", index=False)
    winner = val.model.iloc[0]
    print(val.to_string(index=False), flush=True)
    print("Selected:", winner, flush=True)
    enc, mods, tp = train_models(tr2, t)
    inc2 = (
        pd.read_csv(OUT / "temporal_selected_predictions.csv")
        .set_index("video_id")
        .loc[t.video_id, "prediction"]
        .to_numpy()
    )
    tp = blends(tp, inc2)
    res = table(t.strict_target, tp)
    res["selected"] = res.model.eq(winner)
    res.to_csv(OUT / "semantic_test_metrics.csv", index=False)
    print(res.to_string(index=False), flush=True)
    pd.DataFrame({"video_id": t.video_id, "actual": t.strict_target, **tp}).to_csv(
        OUT / "semantic_all_predictions.csv", index=False
    )
    p = tp[winner]
    q = float(np.quantile(np.abs(v.strict_target.to_numpy() - vp[winner]), 0.8))
    pd.DataFrame(
        {
            "video_id": t.video_id,
            "actual": t.strict_target,
            "prediction": p,
            "actual_ratio": 2**t.strict_target,
            "predicted_ratio": 2**p,
            "lower_ratio": 2 ** (p - q),
            "upper_ratio": 2 ** (p + q),
        }
    ).to_csv(OUT / "semantic_selected_predictions.csv", index=False)
    joblib.dump(
        dict(winner=winner, enc=enc, models=mods, train=tr2, refs=r2, interval_q=q),
        OUT / "semantic_model.joblib",
        compress=3,
    )
    et = embed(enc, tr2)
    eq = embed(enc, t)
    sim = 0.55 * (eq[0] @ et[0].T) + 0.30 * (eq[1] @ et[1].T) + 0.15 * (eq[2] @ et[2].T)
    eligible = (
        t.channel_id.to_numpy()[:, None] == tr2.channel_id.to_numpy()[None, :]
    ) & (
        t.published_at.to_numpy(dtype="datetime64[ns]")[:, None]
        > tr2.published_at.to_numpy(dtype="datetime64[ns]")[None, :]
    )
    sim = np.where(eligible, sim, -2)
    rows = []
    for i in range(len(t)):
        for j in np.argsort(sim[i])[-3:][::-1]:
            if sim[i, j] > -1.5:
                rows.append(
                    dict(
                        video_id=t.video_id.iloc[i],
                        reference_id=tr2.video_id.iloc[j],
                        reference_title=tr2.title.iloc[j],
                        similarity=float(sim[i, j]),
                        reference_ratio=float(2 ** tr2.strict_target.iloc[j]),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "semantic_neighbors.csv", index=False)


def predict_semantic(bundle, raw, old, temporal):
    q = transform(prepare(raw), bundle["refs"])
    name = bundle["winner"]
    inc = predict_temporal(temporal, raw, old)
    if name == "Creator-specific incumbent":
        return inc
    with threadpool_limits(limits=3):
        x = design(bundle["enc"], bundle["train"], q)
    if " blend " in name:
        key, w = name.rsplit(" blend ", 1)
        w = float(w)
        return w * bundle["models"][key].predict(x) + (1 - w) * inc
    return bundle["models"][name].predict(x)


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
