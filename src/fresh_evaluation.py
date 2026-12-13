"""Score a genuinely new snapshot without retraining. Supply a separate eligible CSV.
Input columns match videos_eligible.csv; observation date explicitly required.
"""

from semantic_upgrade import *
import argparse


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv", type=Path)
    p.add_argument("--snapshot-date", required=True)
    args = p.parse_args()
    snapshot = pd.to_datetime(args.snapshot_date, utc=True)
    old_snapshot = pd.Timestamp("2026-09-10", tz="UTC")
    if snapshot <= old_snapshot:
        raise SystemExit("Snapshot must be later than original collection date.")
    raw = pd.read_csv(args.csv)
    old_ids = set(
        pd.read_csv(ROOT / "data/raw/videos_raw.csv", usecols=["video_id"]).video_id
    )
    bundle = joblib.load(OUT / "semantic_model.joblib")
    old = joblib.load(OUT / "training_only_model.joblib")
    temp = joblib.load(OUT / "temporal_model.joblib")
    raw["published_at"] = pd.to_datetime(raw.published_at, utc=True)
    raw["video_age_days"] = (snapshot - raw.published_at).dt.total_seconds() / 86400
    raw = raw.loc[
        ~raw.video_id.isin(old_ids)
        & raw.channel_id.isin(bundle["refs"].index)
        & (raw.published_at > old_snapshot)
        & raw.video_age_days.between(90, 730)
        & raw.duration_minutes.ge(3)
        & raw.view_count.gt(0)
    ].drop_duplicates("video_id")
    if len(raw) < 30:
        raise SystemExit(
            f"Only {len(raw)} eligible new videos. Need at least 30; wait for the 90-day minimum age or collect a later snapshot."
        )
    t = transform(prepare(raw), bundle["refs"])
    pred = predict_semantic(bundle, raw, old, temp)
    prev = predict_temporal(temp, raw, old)
    result = table(
        t.strict_target,
        {
            "Frozen selected model": pred,
            "Frozen previous model": prev,
            "Zero baseline": np.zeros(len(t)),
        },
    )
    out = ROOT / "outputs/fresh"
    out.mkdir(exist_ok=True)
    result.to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(
        {"video_id": t.video_id, "actual": t.strict_target, "prediction": pred}
    ).to_csv(out / "predictions.csv", index=False)
    print(result.to_string(index=False))
    print(
        "Note: frozen historical reference, different observation date; not same-age longitudinal outcomes."
    )


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
