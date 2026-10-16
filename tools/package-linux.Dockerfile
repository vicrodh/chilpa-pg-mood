FROM python:3.13-slim-bookworm@sha256:a1165e272e578941b84abc79e4ab38a0305cd12803a5c4247979ac7655f4d641
RUN apt-get update && apt-get install -y --no-install-recommends binutils libstdc++6 libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --only-binary=:all: -r /tmp/requirements.txt pyinstaller==6.16.0
ENV PYINSTALLER_CONFIG_DIR=/tmp/pyinstaller
ENV PYTHONDONTWRITEBYTECODE=1
WORKDIR /source
