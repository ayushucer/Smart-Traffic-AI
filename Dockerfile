# Lightweight CPU production image for Smart-Traffic-AI (Python 3.12 + FastAPI + YOLOv8 + RapidOCR)
FROM python:3.12-slim

ARG INSTALL_OPTIONAL_MODELS=true

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    YOLO_CONFIG_DIR=/tmp/Ultralytics \
    MALLOC_ARENA_MAX=2 \
    OMP_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=2 \
    MKL_NUM_THREADS=2 \
    PORT=8000

WORKDIR /app

# Install Linux runtime libraries required by OpenCV, Matplotlib, FFmpeg MP4 output, and PyTorch CPU
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        curl \
        ffmpeg \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
        libsm6 \
        libxext6 \
        libxrender1 \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only Python packages cleanly
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r /app/requirements.txt

# Copy application source and startup entrypoint
COPY app /app/app
COPY start.sh /app/start.sh
RUN sed -i 's/\r$//' /app/start.sh && chmod +x /app/start.sh

# Create writable directories & prefetch verified model weights cleanly
RUN mkdir -p /app/models /app/data/plates /app/data/evidence /app/data/outputs /app/uploads /tmp/matplotlib /tmp/Ultralytics \
    && python -c "from ultralytics import YOLO; YOLO('/app/models/yolov8n.pt')" \
    && if [ "$INSTALL_OPTIONAL_MODELS" = "true" ]; then \
        (curl -fsSL -o /app/models/helmet.pt "https://huggingface.co/sharathhhhh/safetyHelmet-detection-yolov8/resolve/main/best.pt" \
            && python -c "from ultralytics import YOLO; YOLO('/app/models/helmet.pt')") || rm -f /app/models/helmet.pt; \
        (curl -fsSL -o /app/models/license_plate.pt "https://huggingface.co/Koushim/yolov8-license-plate-detection/resolve/main/best.pt" \
            && python -c "from ultralytics import YOLO; YOLO('/app/models/license_plate.pt')") || rm -f /app/models/license_plate.pt; \
    fi

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=25s --retries=3 \
    CMD python -c "import os, urllib.request; port = os.environ.get('PORT', '8000'); urllib.request.urlopen(f'http://127.0.0.1:{port}/api/health', timeout=5)"

# Keep --workers 1 so in-memory TrafficDetector state and SQLite writes stay single-process
CMD ["sh", "/app/start.sh"]
