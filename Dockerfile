FROM node:22-slim AS frontend
WORKDIR /frontend
COPY frontend/package*.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

FROM python:3.13-slim
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl ffmpeg libgomp1 libsndfile1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 --shell /bin/sh user \
    && mkdir -p /app \
    && chown user:user /app

WORKDIR /app
COPY requirements.txt ./
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        torch==2.9.1 torchvision==0.24.1 \
    && python -m pip install --no-cache-dir -r requirements.txt \
        onnxruntime==1.32.0 huggingface_hub==1.33.0

ENV HOME=/home/user \
    PYTHONPATH=/app \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
    BIOMATRIX_EXT_MODELS=/app/models \
    BIOMATRIX_VISION_V2=/app/models/bioclip2_v2 \
    BIOMATRIX_DEVICE=cpu \
    CUDA_VISIBLE_DEVICES="" \
    BIOMATRIX_SERVE_FRONTEND_DIST=1 \
    BIRDNET_APP_DATA=/app/models/birdnet \
    PORT=7860

COPY --chown=user:user src/ ./src/
COPY --chown=user:user scripts/download_models.py scripts/collect_perch.py ./scripts/
COPY --chown=user:user dashboard/ ./dashboard/
COPY --chown=user:user frontend/public/data/ ./frontend/public/data/
COPY --from=frontend --chown=user:user /frontend/dist/ ./frontend/dist/
COPY --chown=user:user --chmod=755 docker/prefetch_models.sh docker/start_hf_space.sh ./docker/

USER user
ARG PREFETCH_MODELS=1
RUN if [ "$PREFETCH_MODELS" = 1 ]; then ./docker/prefetch_models.sh; fi

CMD ["/app/docker/start_hf_space.sh"]
