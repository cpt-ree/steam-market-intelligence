"""
feature_engineering.py

Single source of truth for turning a game's raw attributes into the
numeric feature vector used by both the tier classifier and the
review-score regressor.

This exact file is used during training (train_models.py) AND is copied
unchanged into the backend (backend/app/feature_engineering.py) so the
features used at training time and at live-prediction time can never
drift apart.
"""

import ast

import pandas as pd

# Fixed, hand-picked lists of the most common genres/categories/tags in the
# Steam catalog (selected by frequency analysis of the dataset). A fixed
# list keeps the feature vector a constant, known size and order, which
# both XGBoost and SHAP rely on.
TOP_GENRES = [
    "Indie", "Casual", "Action", "Adventure", "Simulation",
    "Strategy", "RPG", "Early Access", "Free To Play", "Sports",
]

TOP_CATEGORIES = [
    "Single-player", "Multi-player", "Steam Achievements", "Full controller support",
    "Steam Cloud", "Steam Trading Cards", "PvP", "Co-op", "Steam Leaderboards", "Online Co-op",
]

TOP_TAGS = [
    "2D", "3D", "Atmospheric", "Pixel Graphics", "Story Rich", "Exploration",
    "Funny", "Horror", "Multiplayer", "Singleplayer", "Puzzle", "Colorful",
    "Cute", "First-Person", "Early Access",
]

NUMERIC_FEATURES = [
    "price", "dlc_count", "required_age", "achievements",
    "num_supported_languages", "has_full_audio",
    "is_windows", "is_mac", "is_linux", "release_year",
]

# The exact, ordered list of every column the trained models expect.
# Training and live prediction both build their feature vectors in this order.
FEATURE_COLUMNS = (
    NUMERIC_FEATURES
    + [f"genre_{g}" for g in TOP_GENRES]
    + [f"category_{c}" for c in TOP_CATEGORIES]
    + [f"tag_{t}" for t in TOP_TAGS]
)

DEFAULT_RELEASE_YEAR = 2024  # used if a record has no usable release year


def _ensure_list(value):
    """Accepts either a real Python list (e.g. from a JSON API request) or a
    stringified list (e.g. "['Action', 'Indie']" read from a CSV column) and
    always returns a plain list of strings."""
    if isinstance(value, list):
        return value
    if isinstance(value, str) and value.strip().startswith("["):
        try:
            parsed = ast.literal_eval(value)
            return parsed if isinstance(parsed, list) else []
        except (ValueError, SyntaxError):
            return []
    return []


def build_feature_vector(record):
    """Builds one feature dictionary from a single game record.

    `record` can be a plain dict (e.g. an API request payload) or a pandas
    Series (e.g. one row of a training DataFrame) — both support the same
    `record.get(key, default)` access used below.
    """
    genres = _ensure_list(record.get("genres", []))
    categories = _ensure_list(record.get("categories", []))
    tags = _ensure_list(record.get("tags", []))
    supported_languages = _ensure_list(record.get("supported_languages", []))
    full_audio_languages = _ensure_list(record.get("full_audio_languages", []))

    features = {
        "price": float(record.get("price") or 0.0),
        "dlc_count": float(record.get("dlc_count") or 0.0),
        "required_age": float(record.get("required_age") or 0.0),
        "achievements": float(record.get("achievements") or 0.0),
        "num_supported_languages": float(len(supported_languages)),
        "has_full_audio": 1.0 if len(full_audio_languages) > 0 else 0.0,
        "is_windows": 1.0 if record.get("windows", True) else 0.0,
        "is_mac": 1.0 if record.get("mac", False) else 0.0,
        "is_linux": 1.0 if record.get("linux", False) else 0.0,
        "release_year": float(record.get("release_year") or DEFAULT_RELEASE_YEAR),
    }

    for genre in TOP_GENRES:
        features[f"genre_{genre}"] = 1.0 if genre in genres else 0.0

    for category in TOP_CATEGORIES:
        features[f"category_{category}"] = 1.0 if category in categories else 0.0

    for tag in TOP_TAGS:
        features[f"tag_{tag}"] = 1.0 if tag in tags else 0.0

    return features


def vectorize(record):
    """Returns the feature values for one record as a plain list, in the
    exact order defined by FEATURE_COLUMNS — this is what gets fed directly
    into the trained XGBoost models at prediction time."""
    features = build_feature_vector(record)
    return [features[column] for column in FEATURE_COLUMNS]


def build_feature_dataframe(df):
    """Builds the full feature matrix (as a DataFrame) for many game
    records at once, e.g. the entire training set."""
    rows = [build_feature_vector(row) for _, row in df.iterrows()]
    return pd.DataFrame(rows, columns=FEATURE_COLUMNS)