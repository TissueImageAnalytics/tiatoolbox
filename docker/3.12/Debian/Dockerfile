FROM python:3.12-slim-bookworm

ARG TOOLBOX_VER

# Install runtime dependencies + temporary build tools, install tiatoolbox, then clean up
RUN apt-get -y update && apt-get -y install --no-install-recommends \
    libopenjp2-7-dev libopenjp2-tools \
    sqlite3 libsqlite3-0 \
    libgl1 \
    libglib2.0-0 \
    build-essential \
    && pip3 --no-cache-dir install "tiatoolbox${TOOLBOX_VER:+==${TOOLBOX_VER}}" \
    && apt-get purge -y --auto-remove build-essential \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Set the entry point to bash
ENTRYPOINT ["/bin/bash"]
