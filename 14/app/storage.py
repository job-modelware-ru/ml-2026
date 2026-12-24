from contextlib import contextmanager
from hashlib import file_digest
import os
from pathlib import Path, PurePosixPath
import shutil
import tempfile
import unicodedata

from app.ml.exceptions import PreparationError
from app.ml.pdf_validator import quiet_pdf_diagnostics, validate_pdf
from app.ml.preparation_config import PdfLimits


def limits():
    return PdfLimits(max_file_bytes=int(os.environ.get("WAYBILL_MAX_PDF_BYTES", 50 * 1024**2)),
                     max_pages=int(os.environ.get("WAYBILL_MAX_PDF_PAGES", 20)))


def root():
    return Path(os.environ.get("WAYBILL_STORAGE_ROOT", "/srv/waybill/documents")).resolve()


def safe_path(key):
    base = root()
    parts = PurePosixPath(key)
    if not key or parts.is_absolute() or ".." in parts.parts or "\\" in key:
        raise ValueError("invalid_storage_key")
    result = (base / parts).resolve()
    if not result.is_relative_to(base):
        raise ValueError("invalid_storage_key")
    return result


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def checked_file(key, digest):
    path = safe_path(key)
    if not path.is_file():
        raise FileNotFoundError("artifact_missing")
    if sha256(path) != digest:
        raise ValueError("artifact_corrupt")
    return path


def safe_name(name):
    if not name or len(name.encode("utf-8")) > 255 or any(c in name for c in "/\\:") or name in {".", ".."}:
        raise PreparationError("invalid_filename")
    if any(unicodedata.category(c).startswith("C") for c in name):
        raise PreparationError("invalid_filename")
    return name


def reserve_space(path, additional=0):
    reserve = int(os.environ.get("WAYBILL_STORAGE_RESERVE_BYTES", 20 * 1024**3))
    if shutil.disk_usage(path).free < reserve + additional:
        raise PreparationError("storage_space_limit")


@contextmanager
def staged_pdf(file):
    settings = limits()
    directory = safe_path("pdf")
    directory.mkdir(parents=True, exist_ok=True)
    reserve_space(directory, settings.max_file_bytes)
    with tempfile.TemporaryDirectory(prefix=".upload-", dir=directory) as temp:
        path = Path(temp) / "upload"
        size = 0
        with path.open("xb") as target:
            while block := file.read(1024 * 1024):
                size += len(block)
                if size > settings.max_file_bytes:
                    raise PreparationError("file_size_limit")
                target.write(block)
            target.flush()
            os.fsync(target.fileno())
        quiet_pdf_diagnostics()
        with validate_pdf(path, settings) as pdf:
            digest = pdf.source_sha256
            yield path, f"pdf/{digest}.pdf", digest, size, len(pdf.pages)


def publish_pdf(staged, key, digest):
    target = safe_path(key)
    try:
        os.link(staged, target)
    except FileExistsError:
        checked_file(key, digest)
    else:
        fd = os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
