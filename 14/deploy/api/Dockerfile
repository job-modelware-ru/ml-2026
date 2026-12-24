FROM python:3.11-slim-bookworm@sha256:ef56ae98435cc40d8a27020b0b32a9941515acd5840f0fba34858bb34dd362d1 AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

COPY deploy/api/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --only-binary=:all: -r /tmp/requirements.txt && pip check \
    && groupadd --gid 10001 waybill \
    && useradd --uid 10001 --gid waybill --create-home waybill \
    && install -d -o waybill -g waybill -m 0750 /srv/waybill/documents

COPY app/__init__.py ./app/__init__.py
COPY app/api ./app/api
COPY app/config ./app/config
COPY app/db ./app/db
COPY app/ml/classes.v1.json app/ml/field_schema.py app/ml/exceptions.py app/ml/field_occupancy.py app/ml/manual_review.py app/ml/normalization.py app/ml/field_candidates.py app/ml/validation.py app/ml/validation.v1.yaml app/ml/pdf_validator.py app/ml/preparation_config.py ./app/ml/
COPY app/worker/__init__.py app/worker/validation.py ./app/worker/
COPY app/storage.py ./app/storage.py
COPY alembic.ini .
COPY migrations ./migrations
ADD --chmod=644 --checksum=sha256:d9bbb469128e88a974c78e76457c3910babb4649447d901af19a60335a09ee1e https://raw.githubusercontent.com/swagger-api/swagger-ui/v5.32.0/dist/swagger-ui-bundle.js /app/swagger/swagger-ui-bundle.js
ADD --chmod=644 --checksum=sha256:b024df29b02b4943bf95cb835fce9d19d4559c14e374b0dd36a89b27a223a2da https://raw.githubusercontent.com/swagger-api/swagger-ui/v5.32.0/dist/swagger-ui.css /app/swagger/swagger-ui.css
RUN chmod 0755 /app/swagger
USER waybill
EXPOSE 8000
CMD ["python", "-m", "app.api"]

FROM runtime AS tests
COPY app/worker ./app/worker
COPY tests/unit ./tests/unit
CMD ["python", "-m", "unittest", "discover", "-s", "tests/unit", "-v"]

FROM runtime AS release
