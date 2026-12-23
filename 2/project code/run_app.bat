@echo off
REM ============================================================
REM  QuantTunnel: запуск веб-приложения одной командой (Windows)
REM  Откроет: http://localhost:8501  (бэкенд: http://127.0.0.1:8000)
REM ============================================================
setlocal
cd /d "%~dp0ML_QuantTunnel"
set DDE_BACKEND=pytorch
set PYTHONUTF8=1

echo [1/3] Запускаю бэкенд (FastAPI, порт 8000)...
start "QuantTunnel-backend" /min cmd /c "set DDE_BACKEND=pytorch&& set PYTHONUTF8=1&& python -m uvicorn webapp.backend:app --host 127.0.0.1 --port 8000"

echo [2/3] Жду готовности бэкенда (первый старт грузит модели ~30-60 c)...
:wait_backend
timeout /t 3 /nobreak >nul
powershell -NoProfile -Command "try { $r = Invoke-WebRequest -UseBasicParsing -Uri http://127.0.0.1:8000/api/health -TimeoutSec 2; exit 0 } catch { exit 1 }" 2>nul
if errorlevel 1 goto wait_backend
echo       Бэкенд готов.

echo [3/3] Запускаю фронтенд (Streamlit, порт 8501)...
start "QuantTunnel-frontend" /min cmd /c "set DDE_BACKEND=pytorch&& set PYTHONUTF8=1&& python -m streamlit run webapp/frontend.py --server.port 8501 --server.headless true"

timeout /t 5 /nobreak >nul
start "" http://localhost:8501

echo.
echo  Готово: приложение открыто в браузере (http://localhost:8501).
echo  Сценарий показа демо: ML_QuantTunnel\docs\demo_onepage.md
echo  Резерв без запуска:   ML_QuantTunnel\docs\presentation.html
echo  Закрытие: закройте окна QuantTunnel-backend / QuantTunnel-frontend.
echo.
pause