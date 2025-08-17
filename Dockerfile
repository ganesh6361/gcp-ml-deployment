FROM python:3.10-slim

# Faster installs + basic build tools (not compiling sklearn wheels normally, but safe)
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install deps first for better layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# App code
COPY predictor.py .

# Model directory (empty at build time unless you choose to COPY a model into image)
RUN mkdir -p /model

# Env defaults that Vertex AI expects
ENV PORT=8080
ENV MODEL_GCS_URI=""

# Health + predict routes are /health and /predict
EXPOSE 8080

# Use gunicorn in production
CMD ["gunicorn", "-b", "0.0.0.0:8080", "predictor:app"]
