# JINXAI RF-AI COMPUTE SYSTEM v4.6.0 — Universal Multi-Cloud Production Dockerfile
# Compatible with: Hugging Face Spaces (Docker), Render, Fly.io, Railway, Google Cloud Run, and VPS Docker.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 \
    PORT=7860 \
    JINXAI_ACCEL_MODE=gcloud_cgpu_first \
    JINXAI_GEMINI_MODEL=gemini-flash-lite-latest

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY jinxai_server.py sd_rf_pipeline.py jinxai_tui.py ./
COPY jinxai_core ./jinxai_core
COPY static ./static
COPY shaders ./shaders
COPY README.md MODEL_ROADMAP_28.md PROGRESSIONS_AND_MILESTONES.md ./

RUN mkdir -p /app/jinxai_data && chmod -R 777 /app/jinxai_data

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import os,urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\",\"7860\")}/healthz', timeout=4)" || exit 1

CMD ["sh", "-c", "python jinxai_server.py --no-daemon --host 0.0.0.0 --port ${PORT:-7860}"]
