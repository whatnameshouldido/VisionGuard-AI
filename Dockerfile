FROM python:3.11-slim-bookworm AS base

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /srv/visionguard
RUN useradd --create-home --uid 10001 visionguard \
    && install -d -o visionguard -g visionguard /var/lib/visionguard/uploads

FROM base AS dashboard
COPY requirements-ui.txt ./
RUN python -m pip install --no-cache-dir -r requirements-ui.txt
COPY app/views ./app/views
COPY app/__init__.py ./app/__init__.py
COPY app/core/__init__.py app/core/demo.py ./app/core/
USER visionguard

FROM base AS runtime
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements-api.txt requirements-onnx.txt requirements-detection.txt ./
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
    torch==2.7.1 torchvision==0.22.1 \
    && python -m pip install --no-cache-dir pillow pandas scikit-learn \
    -r requirements-api.txt -r requirements-onnx.txt -r requirements-detection.txt
COPY app ./app
COPY ml ./ml
COPY worker ./worker
COPY migrations ./migrations
COPY alembic.ini ./
USER visionguard
