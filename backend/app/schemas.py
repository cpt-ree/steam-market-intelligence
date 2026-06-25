"""
schemas.py

Pydantic models defining the API's request/response contract for the
single /api/predict endpoint.
"""

from typing import Dict, List

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    """The raw attributes of a (real or hypothetical) game. Every field has
    a sensible default so a partial form submission still produces a
    valid prediction."""

    price: float = Field(default=0.0, ge=0, description="Price in USD")
    dlc_count: int = Field(default=0, ge=0)
    required_age: int = Field(default=0, ge=0, le=18)
    achievements: int = Field(default=0, ge=0)
    windows: bool = True
    mac: bool = False
    linux: bool = False
    release_year: int = Field(default=2025, ge=1997, le=2030)
    genres: List[str] = Field(default_factory=list)
    categories: List[str] = Field(default_factory=list)
    tags: List[str] = Field(default_factory=list)
    supported_languages: List[str] = Field(default_factory=lambda: ["English"])
    full_audio_languages: List[str] = Field(default_factory=list)


class ShapFeatureImpact(BaseModel):
    """One feature's contribution to a single prediction. A positive
    `impact` pushed the prediction up; a negative `impact` pushed it down."""

    feature: str
    impact: float


class PredictResponse(BaseModel):
    predicted_tier: str
    tier_probabilities: Dict[str, float]
    predicted_review_score: float
    tier_explanation: List[ShapFeatureImpact]
    review_explanation: List[ShapFeatureImpact]