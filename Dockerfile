FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000

WORKDIR /app

# Install existing ML dependencies + FastAPI web dependencies
COPY requirements.txt requirements-web.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements-web.txt

# Copy application code, frontend, trained model, and small sample data
COPY api.py ./
COPY src/ ./src/
COPY frontend/ ./frontend/
COPY models/theft_model.joblib ./models/theft_model.joblib
COPY data/processed/demo_sample.csv ./data/processed/demo_sample.csv
COPY data/processed/model_comparison.csv ./data/processed/model_comparison.csv

# Run as non-root user
RUN useradd --create-home --uid 1000 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

# Honor dynamic $PORT injected by hosts such as Render
CMD ["sh", "-c", "exec uvicorn api:app --host 0.0.0.0 --port ${PORT:-8000}"]
