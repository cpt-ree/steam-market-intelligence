import json
import os

import pandas as pd
from sklearn.metrics import classification_report, f1_score, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier, XGBRegressor

from feature_engineering import FEATURE_COLUMNS, build_feature_dataframe
from itertools import product

PROCESSED_DATA_PATH = "data/games_processed.csv"
ARTIFACTS_DIR = "artifacts"
TIER_LABELS = ["Niche", "Modest", "Established", "Hit"]


def load_processed_data():
    df = pd.read_csv(PROCESSED_DATA_PATH)
    print(f"Loaded {len(df)} processed games.")
    return df

def find_decision_weights(model_kwargs, X_train, y_train, tier_labels):
    """
    Searches for a per-class probability multiplier that improves macro-F1
    at decision time, without retraining or changing the model itself.

    Why this is needed: balanced sample weighting (used above to fight class
    imbalance) can overcorrect, making the model guess rare tiers too eagerly
    and hurting precision more than it helps recall. This function finds a
    correction factor per tier that fixes that, evaluated on a validation
    slice carved out of the TRAINING set only — the real test set is never
    touched here, so this isn't leakage, just calibration.
    """
    X_sub_train, X_val, y_sub_train, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=1, stratify=y_train
    )
    sub_weights = compute_sample_weight(class_weight="balanced", y=y_sub_train)
    val_model = XGBClassifier(**model_kwargs)
    val_model.fit(X_sub_train, y_sub_train, sample_weight=sub_weights)
    val_proba = val_model.predict_proba(X_val)

    # Try a small grid of multipliers per class, keep whichever combination
    # scores best on the validation slice. Niche (index 0) is the fixed
    # anchor at 1.0 since it's the majority class and doesn't need correcting.
    grid = [0.5, 0.75, 1.0, 1.5, 2.0]
    best_score, best_weights = -1, [1.0] * len(tier_labels)
    for combo in product(grid, repeat=len(tier_labels) - 1):
        weights = [1.0] + list(combo)
        preds = (val_proba * weights).argmax(axis=1)
        score = f1_score(y_val, preds, average="macro")
        if score > best_score:
            best_score, best_weights = score, weights

    print(f"Best decision weights found: {dict(zip(tier_labels, best_weights))} (validation macro-F1={best_score:.4f})")
    return best_weights

def train_tier_classifier(X_train, y_train, X_test, y_test, decision_weights, tier_labels):
    print("\nTraining tier classifier (XGBoost multiclass)...")
    sample_weights = compute_sample_weight(class_weight="balanced", y=y_train)

    model = XGBClassifier(
        objective="multi:softprob", num_class=len(tier_labels), n_estimators=200,
        max_depth=5, learning_rate=0.1, eval_metric="mlogloss", random_state=42, n_jobs=1,
    )
    model.fit(X_train, y_train, sample_weight=sample_weights)

    raw_proba = model.predict_proba(X_test)
    raw_preds = raw_proba.argmax(axis=1)
    weighted_preds = (raw_proba * decision_weights).argmax(axis=1)

    print("Tier classifier evaluation — BEFORE threshold-moving:")
    print(classification_report(y_test, raw_preds, target_names=tier_labels))
    print("Tier classifier evaluation — AFTER threshold-moving (this is what gets deployed):")
    print(classification_report(y_test, weighted_preds, target_names=tier_labels))

    return model


def train_review_regressor(X_train, y_train, X_test, y_test):
    print("\nTraining review-score regressor (XGBoost regression)...")
    model = XGBRegressor(
        objective="reg:squarederror",
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.7,
        random_state=42,
        n_jobs=1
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

    X_train, X_test, y_tier_train, y_tier_test, y_review_train, y_review_test = train_test_split(
        X, y_tier, y_review, test_size=0.2, random_state=42, stratify=y_tier
    )

    tier_model_kwargs = dict(
    objective="multi:softprob",
    num_class=len(TIER_LABELS),
    n_estimators=200,
    max_depth=5,
    learning_rate=0.1,
    eval_metric="mlogloss",
    random_state=42,
    n_jobs=1
    )

    decision_weights = find_decision_weights(
    tier_model_kwargs,
    X_train,
    y_tier_train,
    TIER_LABELS
    )
    

    tier_model = train_tier_classifier(X_train,y_tier_train,X_test,y_tier_test,decision_weights,TIER_LABELS)
    review_model = train_review_regressor(X_train, y_review_train, X_test, y_review_test)

    tier_model.save_model(os.path.join(ARTIFACTS_DIR, "tier_classifier.json"))
    review_model.save_model(os.path.join(ARTIFACTS_DIR, "review_regressor.json"))

    with open(os.path.join(ARTIFACTS_DIR, "feature_columns.json"), "w") as f:
        json.dump(FEATURE_COLUMNS, f, indent=2)
    with open(os.path.join(ARTIFACTS_DIR, "tier_label_map.json"), "w") as f:
        json.dump({str(i): label for i, label in enumerate(TIER_LABELS)}, f, indent=2)
    with open(os.path.join(ARTIFACTS_DIR, "tier_decision_weights.json"),"w") as f:
        json.dump(decision_weights, f, indent=2)

    print(f"\nAll artifacts saved to {ARTIFACTS_DIR}/")


if __name__ == "__main__":
    main()