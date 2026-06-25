# ---- Stage 1: Build the React frontend into static files ----
FROM node:20-alpine AS frontend-builder
WORKDIR /frontend
COPY frontend/package.json ./
RUN npm install
COPY frontend/ ./
RUN npm run build

# ---- Stage 2: Python backend, serving the built frontend ----
FROM python:3.11-slim
WORKDIR /app

COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copies main.py, schemas.py, database.py, ml_service.py,
# feature_engineering.py, and artifacts/ (the 4 trained model files) —
# everything the running app needs.
COPY backend/app ./app
COPY backend/artifacts ./artifacts

# Copies the built React app (index.html + JS/CSS bundles) into ./static,
# which main.py mounts and serves for every non-/api route.
COPY --from=frontend-builder /frontend/dist ./static

EXPOSE 8000

# Railway injects a PORT environment variable at runtime; ${PORT:-8000}
# falls back to 8000 if PORT isn't set (e.g. running this image locally).
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]