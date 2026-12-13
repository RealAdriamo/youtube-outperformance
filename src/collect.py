from pathlib import Path
from datetime import datetime, timedelta, timezone
import os

import pandas as pd
from dotenv import load_dotenv
from googleapiclient.discovery import build


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CHANNELS_PATH = PROJECT_ROOT / "config" / "channels.csv"
RAW_DIR = PROJECT_ROOT / "data" / "raw"

RAW_DIR.mkdir(parents=True, exist_ok=True)

load_dotenv(PROJECT_ROOT / ".env")

API_KEY = os.getenv("YOUTUBE_API_KEY")

if not API_KEY:
    raise ValueError("YOUTUBE_API_KEY was not found in .env")

youtube = build("youtube", "v3", developerKey=API_KEY)

COLLECTION_DATE = datetime.now(timezone.utc)

OLDEST_ALLOWED_DATE = COLLECTION_DATE - timedelta(days=730)


def load_channels():
    df = pd.read_csv(CHANNELS_PATH)

    required_columns = {"channel_name", "handle", "sample_group"}

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if df["handle"].duplicated().any():
        duplicates = df.loc[df["handle"].duplicated(), "handle"].tolist()

        raise ValueError(f"Duplicate handles found: {duplicates}")

    print(f"Loaded {len(df)} configured channels.")

    return df


def resolve_channel(handle):
    response = (
        youtube.channels()
        .list(part="id,snippet,contentDetails,statistics", forHandle=handle)
        .execute()
    )

    items = response.get("items", [])

    if not items:
        return None

    item = items[0]

    return {
        "channel_id": item["id"],
        "youtube_channel_title": item["snippet"]["title"],
        "uploads_playlist_id": item["contentDetails"]["relatedPlaylists"]["uploads"],
        "subscriber_count": int(item["statistics"].get("subscriberCount", 0)),
        "channel_view_count": int(item["statistics"].get("viewCount", 0)),
        "channel_video_count": int(item["statistics"].get("videoCount", 0)),
    }


def resolve_all_channels(config_df):
    resolved_rows = []

    for _, row in config_df.iterrows():
        handle = row["handle"]

        print(f"Resolving {handle}...")

        result = resolve_channel(handle)

        if result is None:
            print(f"WARNING: Could not resolve {handle}")
            continue

        resolved_rows.append(
            {
                "configured_channel_name": row["channel_name"],
                "handle": handle,
                "sample_group": row["sample_group"],
                **result,
            }
        )

    return pd.DataFrame(resolved_rows)


def chunks(items, size):
    for i in range(0, len(items), size):
        yield items[i : i + size]


def get_recent_upload_ids(uploads_playlist_id, oldest_allowed_date):
    video_rows = []
    next_page_token = None
    done = False

    while not done:

        response = (
            youtube.playlistItems()
            .list(
                part="contentDetails",
                playlistId=uploads_playlist_id,
                maxResults=50,
                pageToken=next_page_token,
            )
            .execute()
        )

        items = response.get("items", [])

        if not items:
            break

        for item in items:

            video_id = item["contentDetails"]["videoId"]

            published_raw = item["contentDetails"].get("videoPublishedAt")

            if not published_raw:
                continue

            published_at = pd.to_datetime(published_raw, utc=True)

            if published_at >= pd.Timestamp(oldest_allowed_date):
                video_rows.append(
                    {"video_id": video_id, "published_at_playlist": published_at}
                )

        oldest_on_page = min(
            pd.to_datetime(item["contentDetails"]["videoPublishedAt"], utc=True)
            for item in items
            if item["contentDetails"].get("videoPublishedAt")
        )

        if oldest_on_page < pd.Timestamp(oldest_allowed_date):
            done = True

        next_page_token = response.get("nextPageToken")

        if not next_page_token:
            done = True

    return video_rows


def get_video_details(video_ids):

    rows = []

    for batch in chunks(video_ids, 50):

        response = (
            youtube.videos()
            .list(part="snippet,statistics,contentDetails,status", id=",".join(batch))
            .execute()
        )

        for item in response.get("items", []):

            snippet = item["snippet"]
            statistics = item.get("statistics", {})
            content = item["contentDetails"]
            status = item.get("status", {})

            rows.append(
                {
                    "video_id": item["id"],
                    "channel_id": snippet["channelId"],
                    "channel_title": snippet["channelTitle"],
                    "title": snippet["title"],
                    "description": snippet.get("description", ""),
                    "published_at": snippet["publishedAt"],
                    "duration": content["duration"],
                    "view_count": int(statistics.get("viewCount", 0)),
                    "like_count": (
                        int(statistics["likeCount"])
                        if "likeCount" in statistics
                        else None
                    ),
                    "comment_count": (
                        int(statistics["commentCount"])
                        if "commentCount" in statistics
                        else None
                    ),
                    "category_id": snippet.get("categoryId"),
                    "tags": snippet.get("tags", []),
                    "privacy_status": status.get("privacyStatus"),
                }
            )

    return pd.DataFrame(rows)


def collect_all_videos(resolved_channels):

    all_frames = []

    for _, channel in resolved_channels.iterrows():

        print()
        print(f"Collecting " f"{channel['configured_channel_name']}...")

        upload_rows = get_recent_upload_ids(
            channel["uploads_playlist_id"], OLDEST_ALLOWED_DATE
        )

        video_ids = [row["video_id"] for row in upload_rows]

        print(f"Found {len(video_ids)} uploads " f"inside collection window.")

        if not video_ids:
            continue

        video_df = get_video_details(video_ids)

        # Phase 4.10 — attach sampling metadata
        video_df["configured_channel_name"] = channel["configured_channel_name"]

        video_df["source_handle"] = channel["handle"]

        video_df["sample_group"] = channel["sample_group"]

        all_frames.append(video_df)

    if not all_frames:
        return pd.DataFrame()

    return pd.concat(all_frames, ignore_index=True)


if __name__ == "__main__":

    print("Starting YouTube data collection.")
    print(f"Collection date: {COLLECTION_DATE}")
    print(f"Oldest date: {OLDEST_ALLOWED_DATE}")
    print()
    collection_metadata = pd.DataFrame(
        [
            {
                "collection_date": COLLECTION_DATE.isoformat(),
                "oldest_allowed_date": OLDEST_ALLOWED_DATE.isoformat(),
            }
        ]
    )

    collection_metadata.to_csv(RAW_DIR / "collection_metadata.csv", index=False)

    print("Saved collection metadata.")
    print()
    config = load_channels()

    resolved = resolve_all_channels(config)

    resolved.to_csv(RAW_DIR / "channels_resolved.csv", index=False)

    videos = collect_all_videos(resolved)

    videos.to_csv(RAW_DIR / "videos_raw.csv", index=False)

    print()
    print(f"Saved {len(videos)} raw videos.")
