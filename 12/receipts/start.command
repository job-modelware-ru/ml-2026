#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
python=ml/.venv/bin/python
if [[ ! -x "$python" || ! -s ml/models/ocr-lines.joblib || ! -s ml/models/ppocr-v6-cyrillic/inference.onnx ]]; then
  echo "Для запуска подготовьте окружение и веса по инструкции ml/README.md" >&2
  exit 1
fi
if [[ ! -x ml/models/receipts-vision || ml/scripts/vision_ocr.swift -nt ml/models/receipts-vision ]]; then
  swiftc -O ml/scripts/vision_ocr.swift -o ml/models/receipts-vision
fi
if [[ ! -x ml/models/receipt-total || ml/scripts/receipt_total.swift -nt ml/models/receipt-total ]]; then
  swiftc -O ml/scripts/receipt_total.swift -o ml/models/receipt-total
fi
if [[ ! -d frontend/node_modules ]]; then
  npm --prefix frontend ci
fi
npm --prefix frontend run build
port=${RECEIPTS_PORT:-8000}
echo "Откройте http://127.0.0.1:$port"
exec "$python" -m uvicorn backend.app:app --host 127.0.0.1 --port "$port"
