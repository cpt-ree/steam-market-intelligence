"""
test_main.py

A handful of tests for the /api/predict endpoint: a typical request, a
minimal request relying entirely on defaults, and an invalid request.

Run with:
    cd backend
    pytest
"""

import os
import sys

# The app under test is a flat module (no __init__.py), the same way
# uvicorn runs it from inside backend/app/. We add that directory to the
# path here so it can be imported the same way for tests.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "app"))

from fastapi.testclient import TestClient  # noqa: E402

from main import app  # noqa: E402

client = TestClient(app)


def test_predict_returns_valid_response_shape():
    payload = {
        "price": 9.99,
        "dlc_count": 0,
        "required_age": 0,
        "achievements": 20,
        "windows": True,
        "mac": False,
        "linux": False,
        "release_year": 2024,
        "genres": ["Indie", "Action"],
        "categories": ["Single-player", "Steam Achievements"],
        "tags": ["2D", "Atmospheric", "Story Rich"],
        "supported_languages": ["English", "German"],
        "full_audio_languages": ["English"],
    }
    response = client.post("/api/predict", json=payload)
    assert response.status_code == 200

    data = response.json()
    assert data["predicted_tier"] in ["Niche", "Modest", "Established", "Hit"]
    assert 0.0 <= data["predicted_review_score"] <= 100.0
    assert len(data["tier_explanation"]) > 0
    assert len(data["review_explanation"]) > 0
    assert abs(sum(data["tier_probabilities"].values()) - 1.0) < 0.01


def test_predict_handles_minimal_request_using_defaults():
    payload = {"price": 0.0, "genres": ["Free To Play", "Action"]}
    response = client.post("/api/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "predicted_tier" in data
    assert "predicted_review_score" in data


def test_predict_rejects_invalid_price():
    payload = {"price": -10.0}
    response = client.post("/api/predict", json=payload)
    assert response.status_code == 422