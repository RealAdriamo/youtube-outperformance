"""Regularized multi-kernel regression benchmark, selected on chronological validation.
Run after advanced.py; no current-video outcomes used as predictors.
"""

from advanced import *
from sklearn.metrics.pairwise import rbf_kernel
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

SPECS = [
    ("title", "word", (1, 2)),
    ("title", "char_wb", (3, 5)),
    ("description", "word", (1, 2)),
    ("tags", "word", (1, 2)),
]


def text(x, c):
    return x[c].fillna("").astype(str).str.slice(0, 3000).replace("", "empty")


def make_kernels(train, q):
    # Joint matrix only for computational convenience: vocabulary/scaling fitted on training alone.
    z = pd.concat([train, q], ignore_index=True)
    n = len(train)
    cid = z.channel_id.to_numpy()
    same = (cid[:, None] == cid[None, :]).astype("float32")
    group = z.sample_group.to_numpy()
    samegroup = (group[:, None] == group[None, :]).astype("float32")
    kt = np.zeros(same.shape, dtype="float32")
    for c, analyzer, ngram in SPECS:
        v = TfidfVectorizer(
            analyzer=analyzer,
            ngram_range=ngram,
            min_df=2,
            max_features=26000,
            sublinear_tf=True,
            dtype=np.float32,
        )
        v.fit(text(train, c))
        x = v.transform(text(z, c))
        k = (x @ x.T).toarray()
        kt += k * (0.35 if c == "title" else 0.15)
        del k
    # Numerical kernel and linear age / duration trend, both with channel interactions.
    features = NUM.copy()
    features.remove("video_age_days")
    raw = z[features].copy()
    raw["log_age"] = np.log(z.video_age_days)
    scale = StandardScaler().fit(raw.iloc[:n])
    x = np.clip(scale.transform(raw), -6, 6).astype("float32")
    km = rbf_kernel(x, gamma=1 / x.shape[1]).astype("float32")
    linear = (x @ x.T) / x.shape[1]
    age = x[:, -1]
    la = np.outer(age, age)
    dur = x[:, features.index("log_duration")]
    ld = np.outer(dur, dur)
    base = (
        0.4 * same + 0.15 * samegroup + 0.25 * km + 0.2 * linear + 0.25 * la + 0.1 * ld
    )
    interaction = same * (0.35 * kt + 0.25 * km + 0.20 * la + 0.15 * ld)
    return base, kt, interaction, same, n


def predict_candidates(tr, q):
    base, kt, inter, same, n = make_kernels(tr, q)
    y = tr.strict_target.to_numpy()
    mu = y.mean()
    ps = {}
    for weight in (0.5, 2, 5):
        K = base + weight * kt + weight * inter
        for alpha in (0.3, 1, 3, 10):
            A = K[:n, :n].copy()
            A.flat[:: n + 1] += alpha
            coef = cho_solve(
                cho_factor(A, lower=True, check_finite=False),
                (y - mu).astype("float32"),
                check_finite=False,
            )
            ps[f"Kernel text weight {weight:g} / alpha {alpha:g}"] = (
                mu + K[n:, :n] @ coef
            )
        del K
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
    ps = []
    for key in old["components"]:
        scope, name = key.split(" | ")
        m = fit(name, transform(e if scope == "expanded" else a, r), "strict_target")
        ps.append(predict(name, m, v))
    inc = np.mean(ps, axis=0)
    vp = predict_candidates(tr, v)
    vp["Incumbent ensemble"] = inc
    for k in list(vp)[:-1]:
        vp[k + " + incumbent"] = 0.5 * (vp[k] + inc)
    val = pd.DataFrame(
        [
            dict(
                model=k, **metrics(v.strict_target, p), prediction_std=np.std(p, ddof=1)
            )
            for k, p in vp.items()
        ]
    ).sort_values("r2", ascending=False)
    winner = val.model.iloc[0]
    val.to_csv(OUT / "kernel_validation_metrics.csv", index=False)
    print(val.head(12).to_string(index=False), flush=True)
    print("Selected:", winner, flush=True)
    tp = predict_candidates(tr2, t)
    inc = predict_bundle(old, c)
    tp["Incumbent ensemble"] = inc
    for k in list(tp)[:-1]:
        tp[k + " + incumbent"] = 0.5 * (tp[k] + inc)
    results = pd.DataFrame(
        [
            dict(
                model=k,
                selected=k == winner,
                **metrics(t.strict_target, p),
                prediction_std=np.std(p, ddof=1),
                spearman=spearmanr(t.strict_target, p).statistic,
            )
            for k, p in tp.items()
        ]
    ).sort_values("r2", ascending=False)
    results.to_csv(OUT / "kernel_test_metrics.csv", index=False)
    print(results.head(12).to_string(index=False), flush=True)
    print(results[results.selected].to_string(index=False), flush=True)
    pd.DataFrame({"video_id": t.video_id, "actual": t.strict_target, **tp}).to_csv(
        OUT / "kernel_all_predictions.csv", index=False
    )


if __name__ == "__main__":
    main()
