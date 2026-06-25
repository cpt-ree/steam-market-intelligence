"""
clean_and_prepare_data.py

Loads the raw Kaggle Steam dataset and produces a single cleaned CSV
(data/games_processed.csv) that train_models.py trains on.

Run this once, locally, before training:
    cd ml
    python clean_and_prepare_data.py
"""

import ast

import pandas as pd

RAW_DATA_PATH = "data/games_march2025_cleaned.csv"
PROCESSED_DATA_PATH = "data/games_processed.csv"

# Games with fewer total reviews than this are dropped: both their estimated
# owner bucket and their positive-review percentage are too noisy at very
# low sample sizes to be trustworthy training labels.
MIN_REVIEWS_THRESHOLD = 10


def parse_list_field(value):
    """Safely parses a column stored as a stringified Python list,
    e.g. "['Action', 'Indie']" -> ['Action', 'Indie']. Returns [] for
    anything that isn't a valid list (missing values, malformed strings)."""
    if isinstance(value, list):
        return value
    if not isinstance(value, str) or not value.strip().startswith("["):
        return []
    try:
        parsed = ast.literal_eval(value)
        return parsed if isinstance(parsed, list) else []
    except (ValueError, SyntaxError):
        return []


def parse_tags_field(value):
    """The raw 'tags' column is stored as a stringified dict of
    {tag_name: vote_count}, e.g. "{'Indie': 130, 'Casual': 124}". We only
    care about which tags are present, not their vote counts, so this
    returns just the tag names as a plain list — the same shape as
    genres/categories, so downstream code can treat all three identically."""
    if isinstance(value, list):
        return value
    if not isinstance(value, str) or not value.strip().startswith("{"):
        return []
    try:
        parsed = ast.literal_eval(value)
        return list(parsed.keys()) if isinstance(parsed, dict) else []
    except (ValueError, SyntaxError):
        return []


def estimated_owners_to_tier(owners_range):
    """Collapses Steam Spy's 15 bucketed owner ranges (e.g. '20000 - 50000')
    into 4 business-friendly tiers, based on the lower bound of the range."""
    lower_bound = int(owners_range.split(" - ")[0].replace(",", ""))
    if lower_bound < 20_000:
        return "Niche"
    elif lower_bound < 100_000:
        return "Modest"
    elif lower_bound < 1_000_000:
        return "Established"
    else:
        return "Hit"


def clean_and_prepare():
    print(f"Loading raw data from {RAW_DATA_PATH} ...")
    df = pd.read_csv(RAW_DATA_PATH, low_memory=False)
    print(f"Loaded {len(df)} rows.")

    # --- Parse stringified list/dict columns into plain Python lists ---
    df["genres"] = df["genres"].apply(parse_list_field)
    df["categories"] = df["categories"].apply(parse_list_field)
    df["tags"] = df["tags"].apply(parse_tags_field)
    df["supported_languages"] = df["supported_languages"].apply(parse_list_field)
    df["full_audio_languages"] = df["full_audio_languages"].apply(parse_list_field)

    # --- Fix the -1 sentinel in num_reviews_total (means "not enough data"),
    #     so it behaves like a real review count rather than a negative number ---
    df["num_reviews_total"] = df["num_reviews_total"].clip(lower=0)

    # --- Drop games with too few reviews to trust their labels ---
    before = len(df)
    df = df[df["num_reviews_total"] >= MIN_REVIEWS_THRESHOLD].copy()
    print(
        f"Filtered out {before - len(df)} games with fewer than "
        f"{MIN_REVIEWS_THRESHOLD} total reviews. {len(df)} games remain."
    )

    # --- Build the tier label from estimated_owners ---
    df["tier"] = df["estimated_owners"].apply(estimated_owners_to_tier)

    # --- Extract release year as a simple temporal feature ---
    df["release_year"] = pd.to_datetime(df["release_date"], errors="coerce").dt.year
    df["release_year"] = df["release_year"].fillna(df["release_year"].median()).astype(int)

    # --- Winsorize extreme outliers in dlc_count and achievements (almost
    #     certainly bundle/anthology listings rather than typical games) ---
    df["dlc_count"] = df["dlc_count"].clip(upper=df["dlc_count"].quantile(0.99))
    df["achievements"] = df["achievements"].clip(upper=df["achievements"].quantile(0.99))

    # --- Keep only what's needed downstream: identifiers, model inputs, and targets ---
    keep_columns = [
        "appid", "name", "price", "dlc_count", "required_age", "achievements",
        "windows", "mac", "linux", "release_year",
        "genres", "categories", "tags", "supported_languages", "full_audio_languages",
        "tier", "pct_pos_total",
    ]
    df = df[keep_columns]

    print("Tier distribution after cleaning:")
    print(df["tier"].value_counts())
    print("\nTier distribution (proportions):")
    print(df["tier"].value_counts(normalize=True).round(3))

    df.to_csv(PROCESSED_DATA_PATH, index=False)
    print(f"\nSaved cleaned data to {PROCESSED_DATA_PATH}")


if __name__ == "__main__":
    clean_and_prepare()