FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY backend/ ./backend/
COPY frontend/ ./frontend/
COPY scripts/ ./scripts/
COPY data/sample_real_cms.json ./data/

# Generate the synthetic fallback so a cold container always has something to
# serve while the real CMS extract downloads.
RUN python scripts/make_dev_data.py --n 4000 --out data/dev_synthetic.json

EXPOSE 8000

# Render and most PaaS providers inject $PORT.
CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
