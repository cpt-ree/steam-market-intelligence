"""
main.py

The FastAPI application: a single real endpoint (POST /api/predict) plus
static file serving for the built React frontend. With only one endpoint,
there's no need for a separate routers/ package — everything HTTP-related
lives in this one file.

Run locally with:
    cd backend/app
    uvicorn main:app --reload --port 8000
"""

import os

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.database import init_db, save_prediction
from app.ml_service import ml_service
from app.schemas import PredictRequest, PredictResponse

app = FastAPI(title="Steam Market Intelligence Platform", version="1.0.0")

# Allows the React dev server (running on a different port locally) to call
# this API during local development. In production both frontend and
# backend are served from the same origin, so this has no effect there.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def on_startup():
    init_db()


@app.post("/api/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    try:
        request_data = request.model_dump()
        result = ml_service.predict(request_data)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}")

    save_prediction(
        request_data=request_data,
        predicted_tier=result["predicted_tier"],
        predicted_review_score=result["predicted_review_score"],
    )

    return result


# --- Serve the built React app for every other route ---
# This directory is empty in source control; the Docker build copies the
# built frontend/dist contents here. Guarded so local development still
# works fine before the frontend has ever been built.
STATIC_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "static")
if os.path.isdir(STATIC_DIR):
    app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")