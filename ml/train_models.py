"""
train_models.py

Trains both ML models used by the platform:
  1. An XGBoost multiclass classifier predicting a game's owner tier
     (Niche / Modest / Established / Hit) from its metadata.
  2. An XGBoost regressor predicting a game's positive-review percentage
     from the same metadata.

Run this once, locally, after clean_and_prepare_data.py:
    cd ml
    python train_models.py

Trained models, the feature column list, and the tier label map are saved
into artifacts/, and from there get copied into the backend at Docker
build time.
"""

import json
import os

import pandas as pd
from sklearn.metrics import classification_report, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier, XGBRegressor

from feature_engineering import FEATURE_COLUMNS, build_feature_dataframe

PROCESSED_DATA_PATH = "data/games_processed.csv"
ARTIFACTS_DIR = "artifacts"

# Fixed order for the tier classes. A class's index position in this list
# is the integer label the classifier is actually trained on.
TIER_LABELS = ["Niche", "Modest", "Established", "Hit"]


def load_processed_data():
    df = pd.read_csv(PROCESSED_DATA_PATH)
    print(f"Loaded {len(df)} processed games.")
    return df


def train_tier_classifier(X_train, y_train, X_test, y_test):
    print("\nTraining tier classifier (XGBoost multiclass)...")

    # Tier classes are heavily imbalanced (most games are "Niche"), so each
    # training sample is weighted inversely to its class frequency.
    sample_weights = compute_sample_weight(class_weight="balanced", y=y_train)

    model = XGBClassifier(
        objective="multi:softprob",
        num_class=len(TIER_LABELS),
        n_estimators=200,
        max_depth=5,
        learning_rate=0.1,
        eval_metric="mlogloss",
        random_state=42,
    )
    model.fit(X_train, y_train, sample_weight=sample_weights)

    predictions = model.predict(X_test)
    print("Tier classifier evaluation (held-out test set):")
    print(classification_report(y_test, predictions, target_names=TIER_LABELS))

    return model


def train_review_regressor(X_train, y_train, X_test, y_test):
    print("\nTraining review-score regressor (XGBoost regression)...")

    model = XGBRegressor(
        objective="reg:squarederror",
        n_estimators=200,
        max_depth=5,
        learning_rate=0.1,
        random_state=42,
    )
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)
    print(f"Review-score regressor evaluation (held-out test set): MAE={mae:.2f}, R2={r2:.3f}")

    return model


def main():
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)

    df = load_processed_data()

    print("Building feature matrix...")
    X = build_feature_dataframe(df)
    y_tier = df["tier"].map(TIER_LABELS.index)
    y_review = df["pct_pos_total"]

    # The same split (same row indices) is used for both models, so both
    # are evaluated on an identical, directly comparable held-out set.
    X_train, X_test, y_tier_train, y_tier_test, y_review_train, y_review_test = train_test_split(
        X, y_tier, y_review, test_size=0.2, random_state=42, stratify=y_tier
    )

    tier_model = train_tier_classifier(X_train, y_tier_train, X_test, y_tier_test)
    review_model = train_review_regressor(X_train, y_review_train, X_test, y_review_test)

    print(type(tier_model))
    print(type(review_model))
    print(hasattr(tier_model, "_estimator_type"))
    print(hasattr(review_model, "_estimator_type"))
    tier_model.save_model(os.path.join(ARTIFACTS_DIR, "tier_classifier.json"))
    review_model.save_model(os.path.join(ARTIFACTS_DIR, "review_regressor.json"))

    with open(os.path.join(ARTIFACTS_DIR, "feature_columns.json"), "w") as f:
        json.dump(FEATURE_COLUMNS, f, indent=2)

    with open(os.path.join(ARTIFACTS_DIR, "tier_label_map.json"), "w") as f:
        json.dump({str(i): label for i, label in enumerate(TIER_LABELS)}, f, indent=2)

    print(f"\nAll artifacts saved to {ARTIFACTS_DIR}/")


if __name__ == "__main__":
    main()