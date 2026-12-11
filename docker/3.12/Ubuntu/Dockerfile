FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive \
    VIRTUAL_ENV=/venv \
    PATH="/venv/bin:$PATH"

ARG TOOLBOX_VER

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.12 \
    python3.12-venv \
    python3.12-dev \
    build-essential \
    libopenjp2-7-dev \
    libopenjp2-tools \
    sqlite3 \
    libsqlite3-0 \
    libgl1 \
    libglib2.0-0t64 \
    && python3.12 -m venv /venv \
    && pip install --no-cache-dir "tiatoolbox${TOOLBOX_VER:+==${TOOLBOX_VER}}" \
    && apt-get purge -y --auto-remove build-essential python3.12-dev \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

ENTRYPOINT ["/bin/bash"]
