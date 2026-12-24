FROM python:3.11-slim-bookworm@sha256:ef56ae98435cc40d8a27020b0b32a9941515acd5840f0fba34858bb34dd362d1

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    YOLO_CONFIG_DIR=/home/waybill/.config \
    YOLO_AUTOINSTALL=false MPLCONFIGDIR=/home/waybill/.config/matplotlib
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 waybill \
    && useradd --uid 10001 --gid waybill --create-home waybill \
    && install -d -o waybill -g waybill -m 0750 /srv/waybill/documents /srv/waybill/models /home/waybill/.config

COPY deploy/worker/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --only-binary=:all: -r /tmp/requirements.txt && pip check

COPY app/__init__.py ./app/__init__.py
COPY app/worker ./app/worker
COPY app/ml ./app/ml
COPY training/scripts ./training/scripts
COPY training/configs/preprocessing.yaml ./training/configs/preprocessing.yaml
USER waybill
CMD ["python", "-m", "app.worker"]
