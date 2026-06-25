"""
database.py

SQLite setup and a single logging table that records every prediction the
app makes (inputs + outputs). There is no UI for this data in v1 — it
exists so every prediction is auditable, and so SQLite is doing real,
useful work in this project rather than sitting unused.
"""

import datetime
import json

from sqlalchemy import Column, DateTime, Float, Integer, String, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

DATABASE_URL = "sqlite:///./predictions.db"

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
Base = declarative_base()


class PredictionLog(Base):
    __tablename__ = "prediction_logs"

    id = Column(Integer, primary_key=True, index=True)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    input_data = Column(String, nullable=False)  # JSON-encoded request payload
    predicted_tier = Column(String, nullable=False)
    predicted_review_score = Column(Float, nullable=False)


def init_db():
    """Creates the SQLite file and the prediction_logs table if they don't exist yet.
    Called once, on app startup."""
    Base.metadata.create_all(bind=engine)


def save_prediction(request_data: dict, predicted_tier: str, predicted_review_score: float):
    """Writes one prediction (its input and both outputs) to SQLite."""
    session = SessionLocal()
    try:
        log_entry = PredictionLog(
            input_data=json.dumps(request_data),
            predicted_tier=predicted_tier,
            predicted_review_score=predicted_review_score,
        )
        session.add(log_entry)
        session.commit()
    finally:
        session.close()