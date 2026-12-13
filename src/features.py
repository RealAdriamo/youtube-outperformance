from pathlib import Path
import ast
import re

import pandas as pd


# --------------------------------------------------
# Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

INPUT_PATH = PROCESSED_DIR / "videos_processed.csv"
OUTPUT_PATH = PROCESSED_DIR / "videos_features.csv"


# --------------------------------------------------
# Load data
# --------------------------------------------------


def load_processed_videos():

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"{INPUT_PATH} does not exist. " "Run src/clean.py first."
        )

    df = pd.read_csv(INPUT_PATH)

    print(f"Loaded {len(df)} processed videos.")

    return df


# --------------------------------------------------
# Title feature helpers
# --------------------------------------------------


def uppercase_ratio(text):

    if pd.isna(text):
        return 0.0

    text = str(text)

    letters = [character for character in text if character.isalpha()]

    if not letters:
        return 0.0

    uppercase_letters = sum(character.isupper() for character in letters)

    return uppercase_letters / len(letters)


def count_tags(value):

    if pd.isna(value):
        return 0

    if isinstance(value, list):
        return len(value)

    value = str(value).strip()

    if not value or value == "[]":
        return 0

    try:
        parsed = ast.literal_eval(value)

        if isinstance(parsed, list):
            return len(parsed)

    except (ValueError, SyntaxError):
        pass

    return 0


# --------------------------------------------------
# Feature engineering
# --------------------------------------------------


def add_features(df):

    df = df.copy()

    df["title"] = df["title"].fillna("").astype(str)

    df["description"] = df["description"].fillna("").astype(str)

    # Title length
    df["title_characters"] = df["title"].str.len()

    df["title_words"] = df["title"].str.split().str.len()

    # Title formatting
    df["title_has_question"] = df["title"].str.contains(r"\?", regex=True).astype(int)

    df["title_has_exclamation"] = df["title"].str.contains("!", regex=False).astype(int)

    df["title_has_number"] = df["title"].str.contains(r"\d", regex=True).astype(int)

    df["title_uppercase_ratio"] = df["title"].apply(uppercase_ratio)

    # Description
    df["description_length"] = df["description"].str.len()

    # Tags
    df["tag_count"] = df["tags"].apply(count_tags)

    # Publishing time
    df["published_at"] = pd.to_datetime(df["published_at"], utc=True, errors="coerce")

    df["upload_weekday"] = df["published_at"].dt.day_name()

    df["upload_hour"] = df["published_at"].dt.hour

    df["upload_month"] = df["published_at"].dt.month

    return df


# --------------------------------------------------
# Main
# --------------------------------------------------

if __name__ == "__main__":

    print("Engineering YouTube video features.")
    print()

    videos = load_processed_videos()

    videos = add_features(videos)

    videos.to_csv(OUTPUT_PATH, index=False)

    print()
    print(f"Saved {len(videos)} videos to:")
    print(OUTPUT_PATH)

    print()
    print("Feature preview:")

    preview_columns = [
        "title",
        "title_characters",
        "title_words",
        "title_has_question",
        "title_has_exclamation",
        "title_has_number",
        "title_uppercase_ratio",
        "description_length",
        "tag_count",
        "upload_weekday",
        "upload_hour",
        "upload_month",
        "outperformance_ratio",
    ]

    print(videos[preview_columns].head())

    print()
    print("Feature engineering complete.")
