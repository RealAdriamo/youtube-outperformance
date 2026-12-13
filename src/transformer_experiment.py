"""Optional pretrained sentence embeddings. Requires a LOCAL sentence-transformers model.
No downloads are initiated. Run: python src/transformer_experiment.py --model PATH
"""

from semantic_upgrade import *
import argparse


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, type=Path)
    args = p.parse_args()
    if not args.model.is_dir():
        raise SystemExit(
            "Provide a local pretrained sentence-transformers model directory."
        )
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(
        str(args.model.resolve()),
        local_files_only=True,
        trust_remote_code=False,
        device="cpu",
    )
    s = prepare(pd.read_csv(ROOT / "data/processed/videos_features.csv"))
    f = prepare(pd.read_csv(ROOT / "data/processed/videos_eligible.csv"))
    a, b, c, e, g, ab, _ = split(s, f)

    def run(raw, query):
        refs = reference(raw)
        tr = transform(raw, refs)
        q = transform(query, refs)
        enc = encfit(tr)
        x = design(enc, tr, tr)
        z = design(enc, tr, q)

        def vector(d):
            t = (
                d.title.fillna("")
                + " [SEP] "
                + d.description.fillna("").str.slice(0, 900)
                + " [SEP] "
                + d.tags.fillna("")
            )
            return model.encode(
                t.tolist(),
                batch_size=32,
                normalize_embeddings=True,
                show_progress_bar=True,
            )

        et = vector(tr)
        eq = vector(q)
        cols = [f"pretrained_{i}" for i in range(et.shape[1])]
        y = tr.strict_target.to_numpy()
        ps = {}
        for label, X, Z in [
            ("Latent topics/history", x, z),
            (
                "Latent topics/history + pretrained",
                pd.concat([x, pd.DataFrame(et, columns=cols)], axis=1),
                pd.concat([z, pd.DataFrame(eq, columns=cols)], axis=1),
            ),
        ]:
            m = CatBoostRegressor(
                iterations=300,
                depth=4,
                learning_rate=0.035,
                l2_leaf_reg=8,
                random_seed=42,
                thread_count=4,
                verbose=False,
                allow_writing_files=False,
                cat_features=CAT,
            )
            m.fit(X, y)
            ps[label] = m.predict(Z)
        return table(q.strict_target, ps), pd.DataFrame(
            {"video_id": q.video_id, "actual": q.strict_target, **ps}
        )

    v, _ = run(e, b)
    v.to_csv(OUT / "transformer_validation_metrics.csv", index=False)
    t, p = run(g, c)
    t["selected_on_validation"] = t.model.eq(v.model.iloc[0])
    t.to_csv(OUT / "transformer_test_metrics.csv", index=False)
    p.to_csv(OUT / "transformer_predictions.csv", index=False)
    print(v.to_string(index=False))
    print(t.to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
