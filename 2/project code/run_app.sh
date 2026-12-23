#!/usr/bin/env bash
# ============================================================
#  QuantTunnel: запуск веб-приложения одной командой (Linux/macOS)
#  Откроет: http://localhost:8501  (бэкенд: http://127.0.0.1:8000)
# ============================================================
set -e
cd "$(dirname "$0")/ML_QuantTunnel"
export DDE_BACKEND=pytorch
export PYTHONUTF8=1

echo "[1/3] Запускаю бэкенд (FastAPI, порт 8000)..."
python -m uvicorn webapp.backend:app --host 127.0.0.1 --port 8000 \
    > /tmp/quanttunnel_backend.log 2>&1 &
BACKEND_PID=$!

echo "[2/3] Жду готовности бэкенда (первый старт грузит модели ~30-60 c)..."
until curl -sf http://127.0.0.1:8000/api/health > /dev/null 2>&1; do
    sleep 3
done
echo "      Бэкенд готов."

echo "[3/3] Запускаю фронтенд (Streamlit, порт 8501)..."
python -m streamlit run webapp/frontend.py --server.port 8501 \
    --server.headless true > /tmp/quanttunnel_frontend.log 2>&1 &
FRONTEND_PID=$!
sleep 5

echo
echo "  Приложение: http://localhost:8501"
echo "  Сценарий показа демо: ML_QuantTunnel/docs/demo_onepage.md"
echo "  Резерв без запуска:   ML_QuantTunnel/docs/presentation.html"
echo "  Остановка: Ctrl+C (убьёт оба сервера)."
echo

trap 'kill $BACKEND_PID $FRONTEND_PID 2>/dev/null' INT TERM
wait