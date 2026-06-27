"""
ml_service.py

The model-serving layer: loads both trained XGBoost models once (when this
module is first imported), builds live feature vectors using
feature_engineering.py, runs both predictions, and explains each one with
SHAP. Everything needed to go from "raw game attributes" to "prediction +
explanation" lives in this one file.
"""

import json
import os

import numpy as np
import pandas as pd
import shap
from xgboost import XGBClassifier, XGBRegressor

import app.feature_engineering as fe

ARTIFACTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "artifacts")

# How many top contributing features to return per prediction. Returning
# all ~45 features in a SHAP chart would be unreadable; the top 8 are
# almost always where the real story is.
TOP_N_SHAP_FEATURES = 8


class MLService:
    def __init__(self):
        self.tier_model = XGBClassifier()
        self.tier_model.load_model(os.path.join(ARTIFACTS_DIR, "tier_classifier.json"))

        self.review_model = XGBRegressor()
        self.review_model.load_model(os.path.join(ARTIFACTS_DIR, "review_regressor.json"))

        with open(os.path.join(ARTIFACTS_DIR, "feature_columns.json")) as f:
            self.feature_columns = json.load(f)

        with open(os.path.join(ARTIFACTS_DIR, "tier_label_map.json")) as f:
            tier_label_map = json.load(f)
        self.tier_labels = [tier_label_map[str(i)] for i in range(len(tier_label_map))]
        
        with open(os.path.join(ARTIFACTS_DIR, "tier_decision_weights.json")) as f:
            self.tier_decision_weights = json.load(f)

        # Safety check: the feature columns saved at training time must
        # exactly match what feature_engineering.py currently produces. If
        # they don't, the models were trained on a different feature set
        # than the one currently being served, and predictions would be
        # silently wrong. This is exactly the kind of bug a fixed,
        # versioned artifact file is meant to catch.
        if self.feature_columns != fe.FEATURE_COLUMNS:
            raise RuntimeError(
                "feature_columns.json does not match the current "
                "feature_engineering.FEATURE_COLUMNS. Retrain the models "
                "with the current feature engineering code before serving."
            )

        self.tier_explainer = shap.TreeExplainer(self.tier_model)
        self.review_explainer = shap.TreeExplainer(self.review_model)

    def _build_feature_row(self, request_data: dict) -> pd.DataFrame:
        vector = fe.vectorize(request_data)
        return pd.DataFrame([vector], columns=self.feature_columns)

    def _top_shap_features(self, shap_values) -> list:
        """Turns a 1D array of SHAP values (one per feature, for one
        prediction) into a sorted list of the most influential features,
        largest absolute impact first."""
        values = np.asarray(shap_values).flatten().tolist()
        impacts = list(zip(self.feature_columns, values))
        impacts.sort(key=lambda pair: abs(pair[1]), reverse=True)
        top_impacts = impacts[:TOP_N_SHAP_FEATURES]
        return [{"feature": name, "impact": round(value, 4)} for name, value in top_impacts]

    def predict(self, request_data: dict) -> dict:
        feature_row = self._build_feature_row(request_data)

        # --- Tier classification ---
        tier_probabilities = self.tier_model.predict_proba(feature_row)[0]
        weighted_probabilities = tier_probabilities * np.array(self.tier_decision_weights)
        predicted_tier_index = int(np.argmax(weighted_probabilities))
        predicted_tier = self.tier_labels[predicted_tier_index]
        tier_probabilities_by_label = {
            label: round(float(prob), 4)
            for label, prob in zip(self.tier_labels, tier_probabilities)
        }

        tier_shap_raw = self.tier_explainer.shap_values(feature_row)
        # Different SHAP versions return multiclass values either as a
        # list of arrays (one per class) or as a single 3D array of shape
        # (n_samples, n_features, n_classes). Both are handled here so the
        # code keeps working regardless of which SHAP version is installed.
        if isinstance(tier_shap_raw, list):
            predicted_class_shap = tier_shap_raw[predicted_tier_index][0]
        else:
            predicted_class_shap = tier_shap_raw[0, :, predicted_tier_index]
        tier_explanation = self._top_shap_features(predicted_class_shap)

        # --- Review score regression ---
        predicted_review_score = float(self.review_model.predict(feature_row)[0])
        predicted_review_score = max(0.0, min(100.0, predicted_review_score))

        review_shap_raw = self.review_explainer.shap_values(feature_row)[0]
        review_explanation = self._top_shap_features(review_shap_raw)

        return {
            "predicted_tier": predicted_tier,
            "tier_probabilities": tier_probabilities_by_label,
            "predicted_review_score": round(predicted_review_score, 2),
            "tier_explanation": tier_explanation,
            "review_explanation": review_explanation,
        }


# Loaded once, when this module is first imported, and reused for every
# request — there is no per-request model loading.
ml_service = MLService()