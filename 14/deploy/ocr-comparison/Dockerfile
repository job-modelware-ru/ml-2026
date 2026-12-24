FROM python:3.11-slim-bookworm@sha256:ef56ae98435cc40d8a27020b0b32a9941515acd5840f0fba34858bb34dd362d1

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True
WORKDIR /workspace
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --only-binary=:all: -r /tmp/requirements.txt \
    && pip install --no-cache-dir --only-binary=:all: --no-deps paddleocr==3.3.3 \
    && pip check
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# The ndarray recognizer uses core cv2 operations. PaddleX guards those
# imports by the name of the GUI distribution, even for headless recognition.
RUN sed -i 's/version = get_dep_version(dep)$/version = get_dep_version("opencv-python-headless" if dep == "opencv-contrib-python" else dep)/' \
      /usr/local/lib/python3.11/site-packages/paddlex/utils/deps.py \
    && python -c "from paddleocr import TextRecognition; from paddlex.utils.deps import is_dep_available; assert is_dep_available('opencv-contrib-python')"
