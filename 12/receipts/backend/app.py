"""Local HTTP adapter for the receipt recognition model."""
from contextlib import asynccontextmanager
import asyncio
from io import BytesIO
import logging
from pathlib import Path
import sys
import subprocess
import tempfile
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from PIL import Image, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'ml' / 'scripts'))
MAX_IMAGE_BYTES = 15 * 1024 * 1024
log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.predictor = None
    app.state.model_lock = asyncio.Lock()
    yield


app = FastAPI(title='Receipts local API', lifespan=lifespan)


@app.get('/api/health')
def health():
    return {'status': 'ok'}


def run_model(path: Path, app: FastAPI, total=None, cache=None):
    if app.state.predictor is None:
        from receipt_predictor import ReceiptPredictor
        app.state.predictor = ReceiptPredictor()
    return app.state.predictor(path, qr_total=total, cache=cache)


@app.post('/api/recognize')
async def recognize(file: Annotated[UploadFile, File()]):
    try:
        data = await file.read(MAX_IMAGE_BYTES + 1)
    finally:
        await file.close()
    if not data:
        raise HTTPException(status_code=400, detail='Файл пустой.')
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail='Размер фотографии не должен превышать 15 МБ.')
    async with app.state.model_lock:
        try:
            return await run_in_threadpool(process_photo, data, app)
        except HTTPException:
            raise
        except Exception:
            log.exception('Receipt recognition failed')
            raise HTTPException(status_code=500, detail='Не удалось распознать чек. Проверьте установку модели.')


def process_photo(data: bytes, app: FastAPI, *, cache=None):
    # Bound decoded image memory and serialize preprocessing alongside inference.
    with tempfile.TemporaryDirectory(prefix='receipts-') as directory:
        path = Path(directory) / 'receipt.png'
        try:
            with Image.open(BytesIO(data)) as image:
                if image.format not in {'JPEG', 'PNG', 'WEBP'}:
                    raise ValueError('unsupported format')
                if image.width * image.height > 50_000_000:
                    raise HTTPException(status_code=413, detail='Разрешение фотографии превышает 50 Мп.')
                image.thumbnail((2000, 2000), Image.Resampling.LANCZOS)
                ImageOps.exif_transpose(image).convert('RGB').save(path, compress_level=1)
        except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
            raise HTTPException(status_code=400, detail='Загрузите корректное изображение JPEG, PNG или WebP.')
        total = None
        reader = ROOT / 'ml/models/receipt-total'
        if reader.is_file():
            try:
                total = subprocess.check_output([str(reader), str(path)], text=True, timeout=5).strip()
                if total == '-':
                    total = None
            except (OSError, subprocess.SubprocessError):
                log.warning('QR total unavailable')
        return run_model(path, app, total, cache)


# Mount last so API routes keep priority over static assets.
frontend = ROOT / 'frontend' / 'dist'
if (frontend / 'index.html').is_file():
    from fastapi.staticfiles import StaticFiles
    app.mount('/', StaticFiles(directory=frontend, html=True), name='frontend')
