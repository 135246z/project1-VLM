ARG BASE_IMAGE=python:3.10-slim
FROM ${BASE_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /workspace

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    libglib2.0-0 \
    libgl1 \
    libusb-1.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml requirements.txt README.md ./
COPY configs ./configs
COPY scripts ./scripts
COPY src ./src
COPY tests ./tests

ARG INSTALL_EXTRAS=dev
RUN python -m pip install --upgrade pip \
    && python -m pip install -e ".[${INSTALL_EXTRAS}]"

CMD ["/bin/bash"]
