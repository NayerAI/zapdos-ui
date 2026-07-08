# Zapdos — instruction leakage analysis dashboard
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    ZAPDOS_DATA_DIR=/data

WORKDIR /app

# Install dependencies first for better layer caching.
COPY backend/requirements.txt /app/backend/requirements.txt
RUN pip install --no-cache-dir -r /app/backend/requirements.txt

# Application code (frontend is served statically by the backend).
COPY backend /app/backend
COPY frontend /app/frontend
COPY scripts /app/scripts

# All persistent state (SQLite db + uploads + results) lives here; mount a volume.
RUN mkdir -p /data
VOLUME ["/data"]

EXPOSE 8000

CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
