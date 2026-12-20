# One image for the orchestrator and all three children (CPU only).
# Pinned by version and digest so a rebuild months later gets the same base image.
FROM python:3.12.16-slim@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    SMARTCAM_ROOT=/app SMARTCAM_OFFLINE=1 SMARTCAM_FAISS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 YOLO_OFFLINE=1 \
    YOLO_CONFIG_DIR=/tmp/ultralytics OMP_NUM_THREADS=4

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements/runtime.txt requirements/runtime.txt
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0 torchvision==0.29.2 \
    && pip install -r requirements/runtime.txt \
    && pip uninstall -y opencv-python && pip install opencv-python-headless==5.1.0.95

COPY smartcam smartcam
COPY configs configs
# Models are NOT baked in: ./artifacts is mounted (built by `make build-models`
# or downloaded from the release). The image itself never needs the internet at run time.
RUN useradd -m app && mkdir -p /tmp/ultralytics /app/runtime && chown -R app /app /tmp/ultralytics
USER app
EXPOSE 8000 8001 8002 8003
