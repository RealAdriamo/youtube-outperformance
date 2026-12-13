"""Offline snapshot benchmark. Run: python src/advanced.py."""

from pathlib import Path
import json, math, re
import numpy as np
import pandas as pd
import joblib
from catboost import CatBoostRegressor, CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    brier_score_loss,
)
from features import add_features

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/advanced"
SEED = 42
CAT = ["channel_id", "sample_group", "upload_weekday", "category_id"]
NUM = [
    "log_duration",
    "video_age_days",
    "title_characters",
    "title_words",
    "title_has_question",
    "title_has_exclamation",
    "title_has_number",
    "title_uppercase_ratio",
    "upload_hour_sin",
    "upload_hour_cos",
    "upload_month_sin",
    "upload_month_cos",
    "log_description_length",
    "tag_count",
    "title_unique_ratio",
    "title_digits",
    "title_punctuation",
    "title_non_ascii",
    "title_has_colon",
    "title_has_currency",
    "title_has_first_person",
    "title_has_superlative",
    "description_links",
    "description_has_chapters",
    "duration_vs_channel",
    "title_length_vs_channel",
    "tag_count_vs_channel",
]
TEXT = ["title_text", "description_text"]
ENG = ["log_likes", "log_comments", "likes_missing", "comments_missing"]


def prepare(df):
    df = add_features(df.copy())
    df["published_at"] = pd.to_datetime(df.published_at, utc=True)
    df["log_duration"] = np.log1p(df.duration_minutes)
    df["log_description_length"] = np.log1p(df.description_length)
    for c, n in [("upload_hour", 24), ("upload_month", 12)]:
        df[c + "_sin"] = np.sin(2 * np.pi * df[c] / n)
        df[c + "_cos"] = np.cos(2 * np.pi * df[c] / n)
    t = df.title.fillna("").astype(str)
    d = df.description.fillna("").astype(str)
    df["title_unique_ratio"] = t.map(
        lambda s: len(set(s.lower().split())) / max(1, len(s.split()))
    )
    for key, pat in {
        "digits": r"\d",
        "punctuation": r"[^\w\s]",
        "non_ascii": r"[^\x00-\x7F]",
        "has_colon": r":",
        "has_currency": r"[$€£]",
        "has_first_person": r"\b(i|my|we|our)\b",
        "has_superlative": r"\b(best|worst|biggest|most|least|fastest|ultimate)\b",
    }.items():
        df["title_" + key] = t.str.count(pat, flags=re.I)
    df["description_links"] = d.str.count(r"https?://")
    df["description_has_chapters"] = d.str.contains(r"\b\d{1,2}:\d{2}\b").astype(int)
    df["title_text"] = t.str.strip().replace("", "emptytitle")
    df["description_text"] = (
        d.str.slice(0, 400).str.strip().replace("", "emptydescription")
    )
    for c in CAT:
        df[c] = df[c].fillna("unknown").astype(str)
    for c in ["like", "comment"]:
        v = pd.to_numeric(df[c + "_count"], errors="coerce")
        df["log_" + c + "s"] = np.log1p(v.clip(lower=0)).fillna(-1)
        df[c + "s_missing"] = v.isna().astype(int)
    return df


def reference(train):
    return train.groupby("channel_id").agg(
        baseline_views=("view_count", "median"),
        duration_ref=("log_duration", "median"),
        title_ref=("title_characters", "median"),
        tag_ref=("tag_count", "median"),
    )


def transform(df, refs):
    df = df.copy()
    r = refs.reindex(df.channel_id).set_axis(df.index)
    if r.isna().any().any():
        raise ValueError("Unknown channel or missing reference")
    df["baseline_views"] = r.baseline_views
    df["duration_vs_channel"] = df.log_duration - r.duration_ref
    df["title_length_vs_channel"] = df.title_characters - r.title_ref
    df["tag_count_vs_channel"] = df.tag_count - r.tag_ref
    df["strict_target"] = np.log2(df.view_count / df.baseline_views)
    return df


def split(sample, full):
    parts = []
    manifest = []
    for cid, g in sample.groupby("channel_id"):
        g = g.sort_values(["published_at", "video_id"])
        nt = math.ceil(0.2 * len(g))
        nv = math.ceil(0.2 * (len(g) - nt))
        a, b, c = g.iloc[: -nt - nv], g.iloc[-nt - nv : -nt], g.iloc[-nt:]
        assert (
            a.published_at.max() < b.published_at.min()
            and b.published_at.max() < c.published_at.min()
        )
        f = full[full.channel_id.eq(cid)]
        early = f[f.published_at < b.published_at.min()]
        final = f[f.published_at < c.published_at.min()]
        parts.append((a, b, c, early, final, pd.concat([a, b])))
        manifest.append(
            dict(
                channel_id=cid,
                channel_title=g.channel_title.iloc[0],
                train_sample=len(a),
                validation=len(b),
                test=len(c),
                train_expanded=len(early),
                refit_expanded=len(final),
                validation_start=b.published_at.min(),
                test_start=c.published_at.min(),
            )
        )
    a, b, c, e, f, ab = [pd.concat(p, ignore_index=True) for p in zip(*parts)]
    assert not set(e.video_id) & set(b.video_id) and not set(f.video_id) & set(
        c.video_id
    )
    return a, b, c, e, f, ab, pd.DataFrame(manifest)


def ridge(alpha, text=True):
    transformers = [
        ("num", StandardScaler(), NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
    ]
    if text:
        transformers += [
            (
                "title_word",
                TfidfVectorizer(
                    ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=12000
                ),
                "title_text",
            ),
            (
                "title_char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=3,
                    sublinear_tf=True,
                    max_features=16000,
                ),
                "title_text",
            ),
            (
                "description",
                TfidfVectorizer(
                    ngram_range=(1, 2), min_df=3, sublinear_tf=True, max_features=10000
                ),
                "description_text",
            ),
        ]
    return make_pipeline(
        ColumnTransformer(transformers), Ridge(alpha=alpha, solver="lsqr")
    )


def cols(name):
    return (
        NUM
        + CAT
        + (
            ENG
            if name == "Engagement nowcast"
            else TEXT if name.startswith("Text") else []
        )
    )


def create(name):
    if name == "Metadata ridge":
        return ridge(20, False)
    if name == "Text ridge":
        return ridge(5)
    if name == "Text ridge strong":
        return ridge(20)
    cls = CatBoostClassifier if name == "Breakout boosted trees" else CatBoostRegressor
    return cls(
        iterations=300,
        depth=6 if name == "Boosted trees deep" else 4,
        learning_rate=0.05,
        l2_leaf_reg=7,
        random_seed=SEED,
        verbose=False,
        thread_count=3,
        allow_writing_files=False,
        cat_features=CAT,
    )


def fit(name, df, target):
    m = create(name)
    w = 1 / np.sqrt(df.channel_id.map(df.channel_id.value_counts()))
    w = w / w.mean()
    if "ridge" in name:
        m.fit(df[cols(name)], df[target], ridge__sample_weight=w)
    else:
        m.fit(df[cols(name)], df[target], sample_weight=w)
    return m


def predict(name, m, df):
    return m.predict(df[cols(name)])


def metrics(y, p):
    return dict(
        mae=mean_absolute_error(y, p),
        rmse=mean_squared_error(y, p) ** 0.5,
        r2=r2_score(y, p),
    )


def run_regression(a, b, c, e, f, ab, strict):
    target = "strict_target" if strict else "log_outperformance"
    protocol = "training_only" if strict else "original_snapshot"
    refs = reference(e if strict else a)
    v = transform(b, refs)
    candidates = []
    vp = {}
    names = [
        "Metadata ridge",
        "Text ridge",
        "Text ridge strong",
        "Boosted trees shallow",
        "Boosted trees deep",
    ]
    for scope, raw in [("balanced", a), ("expanded", e)]:
        tr = transform(raw, refs)
        for name in names:
            key = f"{scope} | {name}"
            m = fit(name, tr, target)
            p = predict(name, m, v)
            vp[key] = p
            candidates.append(dict(model=key, **metrics(v[target], p)))
    ordered = sorted(candidates, key=lambda r: r["mae"])
    top = [r["model"] for r in ordered[:3]]
    vp["Validation top-3 ensemble"] = np.mean([vp[k] for k in top], axis=0)
    vp["Zero baseline"] = np.zeros(len(v))
    for k in ["Validation top-3 ensemble", "Zero baseline"]:
        candidates.append(dict(model=k, **metrics(v[target], vp[k])))
    winner = min(candidates, key=lambda r: r["mae"])["model"]
    print(protocol, "validation winner", winner, flush=True)
    refs_final = reference(f if strict else ab)
    t = transform(c, refs_final)
    final_preds = {}
    models = {}
    for row in ordered:
        key = row["model"]
        scope, name = key.split(" | ")
        tr = transform(f if scope == "expanded" else ab, refs_final)
        m = fit(name, tr, target)
        final_preds[key] = predict(name, m, t)
        models[key] = m
    final_preds["Validation top-3 ensemble"] = np.mean(
        [final_preds[k] for k in top], axis=0
    )
    final_preds["Zero baseline"] = np.zeros(len(t))
    result = pd.DataFrame(
        [
            dict(model=k, selected=k == winner, **metrics(t[target], p))
            for k, p in final_preds.items()
        ]
    )
    result.to_csv(OUT / f"{protocol}_test_metrics.csv", index=False)
    pd.DataFrame(candidates).sort_values("mae").to_csv(
        OUT / f"{protocol}_validation_metrics.csv", index=False
    )
    pred = (
        t[
            [
                "video_id",
                "channel_id",
                "channel_title",
                "sample_group",
                "title",
                "published_at",
                "view_count",
                "baseline_views",
                "channel_median_views",
                target,
            ]
        ]
        .copy()
        .rename(columns={target: "actual"})
    )
    pred["prediction"] = final_preds[winner]
    pred["actual_ratio"] = 2**pred.actual
    pred["predicted_ratio"] = 2**pred.prediction
    q = float(np.quantile(abs(v[target] - vp[winner]), 0.8))
    pred["lower_ratio"] = 2 ** (pred.prediction - q)
    pred["upper_ratio"] = 2 ** (pred.prediction + q)
    pred.to_csv(OUT / f"{protocol}_predictions.csv", index=False)
    components = top if winner == "Validation top-3 ensemble" else [winner]
    bundle = dict(
        protocol=protocol,
        winner=winner,
        components=components,
        models={k: models[k] for k in components if k in models},
        refs=refs_final,
        interval_q=q,
    )
    joblib.dump(bundle, OUT / f"{protocol}_model.joblib", compress=3)
    pd.DataFrame({"video_id": t.video_id, "actual": t[target], **final_preds}).to_csv(
        OUT / f"{protocol}_all_predictions.csv", index=False
    )
    print(result.to_string(index=False), flush=True)
    return bundle, pred, refs, refs_final


def predict_bundle(bundle, df):
    x = transform(prepare(df), bundle["refs"])
    ps = []
    for k in bundle["components"]:
        ps.append(
            np.zeros(len(x))
            if k == "Zero baseline"
            else predict(k.split(" | ")[1], bundle["models"][k], x)
        )
    return np.mean(ps, axis=0)


def run_classifier(train, val, test, final, refs, refs_final):
    a, b, c, d = [
        transform(x, r)
        for x, r in [
            (train, refs),
            (val, refs),
            (test, refs_final),
            (final, refs_final),
        ]
    ]
    for x in [a, b, c, d]:
        x["label"] = (x.strict_target >= 1).astype(int)
    name = "Breakout boosted trees"
    m = fit(name, a, "label")
    p = m.predict_proba(b[cols(name)])[:, 1]
    th = float(
        max(
            np.linspace(0.05, 0.8, 76),
            key=lambda t: f1_score(b.label, p >= t, zero_division=0),
        )
    )
    m = fit(name, d, "label")
    p = m.predict_proba(c[cols(name)])[:, 1]
    y = c.label

    def cm(p, th):
        z = p >= th
        return dict(
            average_precision=average_precision_score(y, p),
            roc_auc=roc_auc_score(y, p),
            precision=precision_score(y, z, zero_division=0),
            recall=recall_score(y, z, zero_division=0),
            f1=f1_score(y, z, zero_division=0),
            brier=brier_score_loss(y, p),
            threshold=th,
        )

    prior = float(d.label.mean())
    pd.DataFrame(
        [
            dict(model="Historical prevalence", **cm(np.full(len(c), prior), 0.5)),
            dict(model=name, **cm(p, th)),
        ]
    ).to_csv(OUT / "breakout_metrics.csv", index=False)
    pd.DataFrame(
        dict(
            video_id=c.video_id,
            actual=y,
            probability=p,
            predicted=(p >= th).astype(int),
        )
    ).to_csv(OUT / "breakout_predictions.csv", index=False)
    joblib.dump(
        dict(model=m, threshold=th, refs=refs_final),
        OUT / "breakout_model.joblib",
        compress=3,
    )


def run_nowcast(train, test, refs):
    tr = transform(train, refs)
    t = transform(test, refs)
    name = "Engagement nowcast"
    m = fit(name, tr, "strict_target")
    p = predict(name, m, t)
    pd.DataFrame([dict(model=name, **metrics(t.strict_target, p))]).to_csv(
        OUT / "engagement_nowcast_metrics.csv", index=False
    )
    pd.DataFrame(
        dict(video_id=t.video_id, actual=t.strict_target, prediction=p)
    ).to_csv(OUT / "engagement_nowcast_predictions.csv", index=False)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sample = prepare(pd.read_csv(ROOT / "data/processed/videos_features.csv"))
    full = prepare(pd.read_csv(ROOT / "data/processed/videos_eligible.csv"))
    assert (
        sample.video_id.is_unique
        and full.video_id.is_unique
        and set(sample.video_id) <= set(full.video_id)
    )
    a, b, c, e, f, ab, manifest = split(sample, full)
    manifest.to_csv(OUT / "split_manifest.csv", index=False)
    print("Split counts", *[len(z) for z in [a, b, c, e, f, ab]], flush=True)
    _, orig, _, _ = run_regression(a, b, c, e, f, ab, False)
    bundle, pred, refs, refs_final = run_regression(a, b, c, e, f, ab, True)
    run_classifier(e, b, c, f, refs, refs_final)
    run_nowcast(f, c, refs_final)
    pred["absolute_error"] = abs(pred.actual - pred.prediction)
    pred["baseline_error"] = abs(pred.actual)
    for group in ["channel_title", "sample_group"]:
        pred.groupby(group).agg(
            n=("actual", "size"),
            mae=("absolute_error", "mean"),
            baseline_mae=("baseline_error", "mean"),
            mean_actual=("actual", "mean"),
            mean_prediction=("prediction", "mean"),
        ).reset_index().to_csv(OUT / f"{group}_errors.csv", index=False)
    rng = np.random.default_rng(SEED)
    g = (
        pred.assign(gain=pred.baseline_error - pred.absolute_error)
        .groupby("channel_id")
        .gain.agg(["sum", "count"])
        .to_numpy()
    )
    ix = rng.integers(0, len(g), (2000, len(g)))
    totals = g[ix].sum(axis=1)
    gains = totals[:, 0] / totals[:, 1]
    coverage = float(
        (
            (pred.actual_ratio >= pred.lower_ratio)
            & (pred.actual_ratio <= pred.upper_ratio)
        ).mean()
    )
    summary = dict(
        snapshot="2026-09-10",
        sample_rows=len(sample),
        eligible_rows=len(full),
        channels=sample.channel_id.nunique(),
        train_sample=len(a),
        validation=len(b),
        test=len(c),
        train_expanded=len(e),
        refit_expanded=len(f),
        strict_winner=bundle["winner"],
        strict_interval_coverage=coverage,
        strict_interval_log2_halfwidth=bundle["interval_q"],
        paired_mae_gain=float((pred.baseline_error - pred.absolute_error).mean()),
        paired_gain_cluster_bootstrap_95=[
            float(x) for x in np.quantile(gains, [0.025, 0.975])
        ],
    )
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(summary, flush=True)


if __name__ == "__main__":
    main()
