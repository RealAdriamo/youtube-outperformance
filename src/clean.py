from pathlib import Path

import isodate
import numpy as np
import pandas as pd


# --------------------------------------------------
# Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

VIDEOS_RAW_PATH = RAW_DIR / "videos_raw.csv"
COLLECTION_METADATA_PATH = RAW_DIR / "collection_metadata.csv"
CHANNELS_RESOLVED_PATH = RAW_DIR / "channels_resolved.csv"

ELIGIBLE_VIDEOS_PATH = PROCESSED_DIR / "videos_eligible.csv"
SAMPLING_MANIFEST_PATH = PROCESSED_DIR / "sampling_manifest.csv"
PROCESSED_VIDEOS_PATH = PROCESSED_DIR / "videos_processed.csv"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# Analysis rules
# --------------------------------------------------

MIN_VIDEO_AGE_DAYS = 90
MAX_VIDEO_AGE_DAYS = 730

MIN_DURATION_SECONDS = 180

MIN_ELIGIBLE_VIDEOS_PER_CHANNEL = 20
MAX_SAMPLED_VIDEOS_PER_CHANNEL = 60

RANDOM_STATE = 42


# --------------------------------------------------
# Load raw data
# --------------------------------------------------


def load_raw_videos():
    if not VIDEOS_RAW_PATH.exists():
        raise FileNotFoundError(f"Raw video data was not found at: {VIDEOS_RAW_PATH}")

    df = pd.read_csv(VIDEOS_RAW_PATH)

    print(f"Loaded {len(df)} raw videos.")

    return df


def load_resolved_channels():
    if not CHANNELS_RESOLVED_PATH.exists():
        raise FileNotFoundError(
            f"Resolved channel data was not found at: " f"{CHANNELS_RESOLVED_PATH}"
        )

    df = pd.read_csv(CHANNELS_RESOLVED_PATH)

    print(f"Loaded {len(df)} resolved channels.")

    return df


# --------------------------------------------------
# Load collection metadata
# --------------------------------------------------


def load_collection_date():
    if not COLLECTION_METADATA_PATH.exists():
        raise FileNotFoundError(
            "collection_metadata.csv was not found. "
            "Run src/collect.py before running src/clean.py."
        )

    metadata = pd.read_csv(COLLECTION_METADATA_PATH)

    if metadata.empty:
        raise ValueError("collection_metadata.csv contains no rows.")

    if "collection_date" not in metadata.columns:
        raise ValueError(
            "collection_metadata.csv does not contain " "a collection_date column."
        )

    collection_date = pd.to_datetime(metadata.loc[0, "collection_date"], utc=True)

    print(f"Collection date: {collection_date}")

    return collection_date


# --------------------------------------------------
# Duration conversion
# --------------------------------------------------


def duration_to_seconds(value):
    try:
        return isodate.parse_duration(value).total_seconds()
    except (TypeError, ValueError):
        return None


# --------------------------------------------------
# Prepare fields needed for cleaning
# --------------------------------------------------


def prepare_video_data(df, collection_date):

    df = df.copy()

    # Convert YouTube publication timestamps into datetimes
    df["published_at"] = pd.to_datetime(df["published_at"], utc=True, errors="coerce")

    # Convert ISO 8601 YouTube durations such as PT12M34S
    # into numeric values.
    df["duration_seconds"] = df["duration"].apply(duration_to_seconds)

    df["duration_minutes"] = df["duration_seconds"] / 60

    # Calculate video age using the SAME timestamp that
    # was recorded when the YouTube data was collected.
    df["video_age_days"] = (
        collection_date - df["published_at"]
    ).dt.total_seconds() / 86400

    return df


# --------------------------------------------------
# Apply video eligibility rules
# --------------------------------------------------


def get_eligible_videos(df):

    df = df.copy()

    age_is_valid = df["video_age_days"].between(
        MIN_VIDEO_AGE_DAYS, MAX_VIDEO_AGE_DAYS, inclusive="both"
    )

    duration_is_valid = df["duration_seconds"] >= MIN_DURATION_SECONDS

    public_is_valid = df["privacy_status"].fillna("").eq("public")

    views_are_valid = pd.to_numeric(df["view_count"], errors="coerce").fillna(0).gt(0)

    eligible_mask = age_is_valid & duration_is_valid & public_is_valid & views_are_valid

    eligible = df.loc[eligible_mask].copy()

    return eligible


# --------------------------------------------------
# Remove channels with insufficient eligible history
# --------------------------------------------------


def remove_insufficient_channels(df):

    counts = df.groupby("channel_id").size()

    valid_channel_ids = counts[counts >= MIN_ELIGIBLE_VIDEOS_PER_CHANNEL].index

    filtered = df[df["channel_id"].isin(valid_channel_ids)].copy()

    return filtered


# --------------------------------------------------
# Calculate channel-normalized performance
# --------------------------------------------------


def add_outperformance_metrics(df):

    df = df.copy()

    channel_baselines = df.groupby("channel_id")["view_count"].median()

    df["channel_median_views"] = df["channel_id"].map(channel_baselines)

    df["outperformance_ratio"] = df["view_count"] / df["channel_median_views"]

    df["log_outperformance"] = np.log2(df["outperformance_ratio"])

    df["breakout"] = (df["outperformance_ratio"] >= 2).astype(int)

    return df


# --------------------------------------------------
# Balance channel representation
# --------------------------------------------------


def create_balanced_sample(df):

    sampled_groups = []

    for channel_id, group in df.groupby("channel_id", sort=False):

        if len(group) > MAX_SAMPLED_VIDEOS_PER_CHANNEL:

            group = group.sample(
                n=MAX_SAMPLED_VIDEOS_PER_CHANNEL, random_state=RANDOM_STATE
            )

        sampled_groups.append(group)

    if not sampled_groups:
        return pd.DataFrame()

    sampled = pd.concat(sampled_groups, ignore_index=True)

    sampled = sampled.sort_values(["channel_id", "published_at"]).reset_index(drop=True)

    return sampled


# --------------------------------------------------
# Create sampling manifest
# --------------------------------------------------


def create_sampling_manifest(
    resolved_channels, prepared_videos, eligible_before_channel_filter, sampled_videos
):

    manifest = resolved_channels[
        ["channel_id", "configured_channel_name", "handle", "sample_group"]
    ].copy()

    raw_counts = (
        prepared_videos.groupby("channel_id").size().rename("raw_uploads").reset_index()
    )

    eligible_counts = (
        eligible_before_channel_filter.groupby("channel_id")
        .size()
        .rename("eligible_uploads")
        .reset_index()
    )

    sampled_counts = (
        sampled_videos.groupby("channel_id")
        .size()
        .rename("sampled_uploads")
        .reset_index()
    )

    manifest = manifest.merge(raw_counts, on="channel_id", how="left")

    manifest = manifest.merge(eligible_counts, on="channel_id", how="left")

    manifest = manifest.merge(sampled_counts, on="channel_id", how="left")

    count_columns = ["raw_uploads", "eligible_uploads", "sampled_uploads"]

    manifest[count_columns] = manifest[count_columns].fillna(0).astype(int)

    manifest["included_in_analysis"] = (
        manifest["eligible_uploads"] >= MIN_ELIGIBLE_VIDEOS_PER_CHANNEL
    )

    manifest["exclusion_reason"] = np.where(
        manifest["included_in_analysis"],
        "",
        ("Fewer than " f"{MIN_ELIGIBLE_VIDEOS_PER_CHANNEL} " "eligible videos"),
    )

    return manifest


# --------------------------------------------------
# Main
# --------------------------------------------------

if __name__ == "__main__":

    print("Cleaning YouTube video data.")
    print()

    # Load source data
    videos = load_raw_videos()

    resolved_channels = load_resolved_channels()

    collection_date = load_collection_date()

    # Prepare timestamps and durations
    prepared = prepare_video_data(videos, collection_date)

    print()
    print(f"Raw videos: {len(prepared)}")

    # Apply video-level eligibility rules
    eligible_before_channel_filter = get_eligible_videos(prepared)

    print(
        "Videos meeting individual eligibility rules: "
        f"{len(eligible_before_channel_filter)}"
    )

    # Remove channels without enough eligible videos
    eligible = remove_insufficient_channels(eligible_before_channel_filter)

    print("Videos remaining after channel-history rule: " f"{len(eligible)}")

    print("Channels remaining: " f"{eligible['channel_id'].nunique()}")

    # Calculate normalized performance using ALL
    # eligible videos from retained channels
    eligible = add_outperformance_metrics(eligible)

    # Save complete eligible dataset
    eligible.to_csv(ELIGIBLE_VIDEOS_PATH, index=False)

    # Create balanced modeling sample
    sampled = create_balanced_sample(eligible)

    sampled.to_csv(PROCESSED_VIDEOS_PATH, index=False)

    # Create channel-level audit trail
    manifest = create_sampling_manifest(
        resolved_channels, prepared, eligible_before_channel_filter, sampled
    )

    manifest.to_csv(SAMPLING_MANIFEST_PATH, index=False)

    print()
    print("Saved:")
    print(f"  {ELIGIBLE_VIDEOS_PATH}")
    print(f"  {PROCESSED_VIDEOS_PATH}")
    print(f"  {SAMPLING_MANIFEST_PATH}")

    print()
    print(f"Final modeling videos: {len(sampled)}")

    print(f"Final modeling channels: " f"{sampled['channel_id'].nunique()}")

    print()
    print("Cleaning complete.")
