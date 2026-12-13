from pathlib import Path
import argparse, os, re, time
from datetime import datetime, timezone
from urllib.request import urlopen
from urllib.parse import urlparse
import pandas as pd
from dotenv import load_dotenv
import isodate

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["thumbnails", "fresh"])
    args = p.parse_args()
    load_dotenv(ROOT / ".env")
    key = os.environ.get("YOUTUBE_API_KEY")
    if not key:
        raise SystemExit("Set YOUTUBE_API_KEY in .env first.")
    from googleapiclient.discovery import build

    api = build("youtube", "v3", developerKey=key, cache_discovery=False)
    stamp = datetime.now(timezone.utc)
    original = pd.read_csv(ROOT / "data/processed/videos_eligible.csv")
    cut = pd.Timestamp("2026-09-10T16:39:18Z")
    channels = original.drop_duplicates("channel_id").set_index("channel_id")
    ids = []
    if args.mode == "thumbnails":
        ids = original.video_id.unique().tolist()
    else:
        for cid in channels.index:
            token = None
            playlist = "UU" + cid[2:]
            while True:
                r = (
                    api.playlistItems()
                    .list(
                        part="contentDetails",
                        playlistId=playlist,
                        maxResults=50,
                        pageToken=token,
                    )
                    .execute()
                )
                items = r.get("items", [])
                dates = []
                for item in items:
                    c = item["contentDetails"]
                    d = pd.to_datetime(c.get("videoPublishedAt"), utc=True)
                    dates.append(d)
                    if pd.notna(d) and d > cut:
                        ids.append(c["videoId"])
                token = r.get("nextPageToken")
                if not token or (dates and min(dates) < cut):
                    break
    rows = []
    folder = ROOT / "data/thumbnails"
    folder.mkdir(exist_ok=True)
    manifest = []
    for i in range(0, len(ids), 50):
        response = (
            api.videos()
            .list(
                part="snippet,statistics,contentDetails,status",
                id=",".join(ids[i : i + 50]),
            )
            .execute()
        )
        for item in response.get("items", []):
            vid = item["id"]
            s = item["snippet"]
            st = item.get("statistics", {})
            c = item["contentDetails"]
            pub = pd.to_datetime(s["publishedAt"], utc=True)
            age = (pd.Timestamp(stamp) - pub).total_seconds() / 86400
            duration = isodate.parse_duration(c["duration"]).total_seconds()
            cid = s["channelId"]
            th = s.get("thumbnails", {})
            if args.mode == "thumbnails":
                if not re.fullmatch(r"[A-Za-z0-9_-]{11}", vid):
                    continue
                best = next(
                    (
                        th[k]["url"]
                        for k in ("maxres", "standard", "high", "medium", "default")
                        if k in th
                    ),
                    None,
                )
                if (
                    not best
                    or urlparse(best).scheme != "https"
                    or not (urlparse(best).hostname or "").endswith(".ytimg.com")
                ):
                    continue
                dest = folder / f"{vid}.jpg"
                if dest.exists():
                    continue
                try:
                    from PIL import Image
                    import io

                    with urlopen(best, timeout=15) as resp:
                        data = resp.read(5_000_001)
                    if len(data) > 5_000_000:
                        continue
                    with Image.open(io.BytesIO(data)) as im:
                        im.convert("RGB").save(dest, "JPEG")
                    manifest.append(
                        dict(
                            video_id=vid,
                            retrieved_at=stamp.isoformat(),
                            source_url=best,
                        )
                    )
                    time.sleep(0.08)
                except (OSError, ValueError) as exc:
                    print("Skipped", vid, exc)
            elif (
                cid in channels.index
                and pub > cut
                and 90 <= age <= 730
                and duration >= 180
                and int(st.get("viewCount", 0)) > 0
            ):
                ch = channels.loc[cid]
                rows.append(
                    dict(
                        video_id=vid,
                        channel_id=cid,
                        channel_title=s["channelTitle"],
                        title=s["title"],
                        description=s.get("description", ""),
                        published_at=pub.isoformat(),
                        duration=c["duration"],
                        duration_seconds=duration,
                        duration_minutes=duration / 60,
                        video_age_days=age,
                        view_count=int(st["viewCount"]),
                        like_count=st.get("likeCount"),
                        comment_count=st.get("commentCount"),
                        category_id=s.get("categoryId"),
                        tags=s.get("tags", []),
                        privacy_status=item.get("status", {}).get("privacyStatus"),
                        sample_group=ch.sample_group,
                        configured_channel_name=ch.configured_channel_name,
                        source_handle=ch.source_handle,
                    )
                )
        print(f"Processed {min(i+50,len(ids))}/{len(ids)} IDs", flush=True)
    if args.mode == "thumbnails":
        if manifest:
            pd.DataFrame(manifest).to_csv(
                folder / f"manifest_{stamp:%Y%m%d_%H%M%S}.csv", index=False
            )
        print("New images:", len(manifest))
    else:
        if not rows:
            raise SystemExit(
                "No eligible new videos yet. Wait until new uploads reach 90 days."
            )
        out = ROOT / "data/fresh"
        out.mkdir(exist_ok=True)
        file = out / f"eligible_{stamp:%Y%m%d_%H%M%S}.csv"
        pd.DataFrame(rows).drop_duplicates("video_id").to_csv(file, index=False)
        print(
            f"Fresh CSV: {file}\nSnapshot timestamp: {stamp.isoformat()}\nRows: {len(rows)}"
        )


if __name__ == "__main__":
    main()
