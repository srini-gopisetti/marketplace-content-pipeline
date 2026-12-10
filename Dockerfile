# Content Pipeline -- hosted image. Python 3.11 (3.9 is end-of-life and the
# runtime libraries already warn on it). Builds a single web process; the
# scheduled daily job runs the same image with a different command.
#
#   docker build -t content-pipeline .
#   docker run -p 8501:8501 --env-file .env content-pipeline
#
# Secrets come in as environment variables (see .env.example); none are
# baked into the image. Data (review_data/, reports/, output/, ...) belongs
# on a mounted volume, not in the image -- those paths are in .dockerignore.

FROM python:3.11-slim

# Keep Python quiet and unbuffered so container logs are live.
# PYTHONPATH=/app makes the `pipeline` package importable for streamlit,
# `python -m pipeline.<pkg>.<module>` self-launches, and the entrypoint
# scripts, without needing an editable install in the image.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app

WORKDIR /app

# System libraries Pillow and numpy wheels expect at runtime. Kept minimal.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libjpeg62-turbo zlib1g libpng16-16 \
    && rm -rf /var/lib/apt/lists/*

# Install dependencies first so the layer caches across code changes.
COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Run as a non-root user -- a security-scan expectation, and good practice.
RUN useradd --create-home --uid 10001 app \
    && mkdir -p /data \
    && chown -R app:app /app /data
COPY --chown=app:app . .
USER app

# Writable data lives on a mount; point the app's output dirs at it.
ENV OUTPUT_DIR=/data/output \
    REVIEW_DATA_DIR=/data/review_data
VOLUME ["/data"]

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')" || exit 1

CMD ["streamlit", "run", "pipeline/app.py", \
     "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
