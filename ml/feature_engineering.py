import ast
import pandas as pd

TOP_GENRES = [
    "Indie", "Casual", "Action", "Adventure", "Simulation",
    "Strategy", "RPG", "Early Access", "Free To Play", "Sports",
]
TOP_CATEGORIES = [
    "Single-player", "Multi-player", "Steam Achievements", "Full controller support",
    "Steam Cloud", "Steam Trading Cards", "PvP", "Co-op", "Steam Leaderboards", "Online Co-op",
]
# Expanded from 15 to the actual top 50 tags by frequency in the cleaned dataset.
# This alone is the single highest-value change: tags carry much finer-grained
# signal than the 33-value genre taxonomy, and 15 tags was leaving most of that
# signal on the table.
TOP_TAGS = [
    "Indie", "Singleplayer", "Adventure", "Action", "Casual", "2D", "Simulation",
    "Strategy", "Atmospheric", "RPG", "Puzzle", "Story Rich", "3D", "Exploration",
    "Pixel Graphics", "Cute", "First-Person", "Colorful", "Multiplayer", "Fantasy",
    "Horror", "Funny", "Anime", "Early Access", "Arcade", "Female Protagonist",
    "Retro", "Relaxing", "Shooter", "Family Friendly", "Sci-fi", "Platformer",
    "Action-Adventure", "Difficult", "Psychological Horror", "Open World", "Survival",
    "Visual Novel", "Free to Play", "Controller", "Great Soundtrack", "Third Person",
    "Co-op", "Comedy", "Stylized", "Mystery", "Realistic", "Dark", "Choices Matter",
    "Top-Down", "Point & Click", "Combat", "Violent", "FPS", "Multiple Endings",
    "Sandbox", "VR", "Cartoony", "Rogue-like", "Physics",
]
NUMERIC_FEATURES = [
    "price", "dlc_count", "required_age", "achievements",
    "num_supported_languages", "has_full_audio",
    "is_windows", "is_mac", "is_linux", "release_year",
    "supports_simplified_chinese", "supports_russian",
]
FEATURE_COLUMNS = (
    NUMERIC_FEATURES
    + [f"genre_{g}" for g in TOP_GENRES]
    + [f"category_{c}" for c in TOP_CATEGORIES]
    + [f"tag_{t}" for t in TOP_TAGS]
)
DEFAULT_RELEASE_YEAR = 2024


def _ensure_list(value):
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
    genres = _ensure_list(record.get("genres", []))
    categories = _ensure_list(record.get("categories", []))
    tags = _ensure_list(record.get("tags", []))
    supported_languages = _ensure_list(record.get("supported_languages", []))
    full_audio_languages = _ensure_list(record.get("full_audio_languages", []))
    screenshots = _ensure_list(record.get("screenshots", []))
    movies = _ensure_list(record.get("movies", []))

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
        "supports_simplified_chinese": 1.0 if "Simplified Chinese" in supported_languages else 0.0,
        "supports_russian": 1.0 if "Russian" in supported_languages else 0.0,
    }
    for genre in TOP_GENRES:
        features[f"genre_{genre}"] = 1.0 if genre in genres else 0.0
    for category in TOP_CATEGORIES:
        features[f"category_{category}"] = 1.0 if category in categories else 0.0
    for tag in TOP_TAGS:
        features[f"tag_{tag}"] = 1.0 if tag in tags else 0.0
    return features


def vectorize(record):
    features = build_feature_vector(record)
    return [features[column] for column in FEATURE_COLUMNS]


def build_feature_dataframe(df):
    rows = [build_feature_vector(row) for _, row in df.iterrows()]
    return pd.DataFrame(rows, columns=FEATURE_COLUMNS)