FROM waybill-analyzer-htr:research

ENV HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TRANSFORMERS_OFFLINE=1 \
    HF_HUB_DISABLE_PROGRESS_BARS=1
USER root
COPY deploy/htr-worker/requirements-queue.txt /tmp/requirements-queue.txt
RUN python -m pip install --no-cache-dir --only-binary=:all: -r /tmp/requirements-queue.txt && python -m pip check
COPY app/ml ./app/ml
COPY app/worker ./app/worker
COPY app/db ./app/db
COPY app/config ./app/config
COPY app/storage.py ./app/storage.py
USER waybill
