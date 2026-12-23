FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_PATH=/models/modd_split_b.onnx \
    MODEL_NAME=modd-yolo11n-split-b \
    MODEL_VERSION=1.0.0 \
    DEFAULT_CONF=0.25

# Minimal system libs for OpenCV + ffmpeg for browser-playable H.264 annotated clips
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    ffmpeg \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /srv

COPY app/api/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY app/api ./app/api
COPY artifacts/models/modd_split_b.onnx /models/modd_split_b.onnx

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1

CMD ["uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
