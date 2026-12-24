from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import re

import pymupdf

from app.ml.exceptions import PreparationError
from app.ml.preparation_config import PdfLimits


@dataclass(frozen=True)
class PageGeometry:
    width: int
    height: int
    width_pt: float
    height_pt: float
    rotation: int


@dataclass(frozen=True)
class ValidatedPdf:
    document: pymupdf.Document
    pages: tuple[PageGeometry, ...]
    dpi: int
    source_sha256: str


def quiet_pdf_diagnostics():
    # The native library can include PDF details in stderr.
    pymupdf.TOOLS.mupdf_display_errors(False)
    pymupdf.TOOLS.mupdf_display_warnings(False)


@contextmanager
def validate_pdf(path: Path, limits: PdfLimits):
    if not path.is_file():
        raise PreparationError("file_not_found")
    try:
        size = path.stat().st_size
        if size == 0:
            raise PreparationError("empty_file")
        if size > limits.max_file_bytes:
            raise PreparationError("file_size_limit")
        with path.open("rb") as source:
            header = source.read(1024)
            if re.search(rb"%PDF-[12]\.\d[\r\n \t]", header) is None:
                raise PreparationError("not_pdf")
            # Use one bounded snapshot for validation, rendering and hash verification.
            source.seek(0)
            data = source.read(size + 1)
            if len(data) != size:
                raise PreparationError("source_changed")
    except OSError as exc:
        raise PreparationError("read_error") from exc

    try:
        document = pymupdf.open(stream=data, filetype="pdf")
    except (RuntimeError, ValueError) as exc:
        raise PreparationError("invalid_pdf") from exc
    with document:
        try:
            if not document.is_pdf:
                raise PreparationError("not_pdf")
            if document.needs_pass or document.xref_get_key(-1, "Encrypt")[0] != "null":
                raise PreparationError("encrypted_pdf")
            if document.is_repaired:
                raise PreparationError("damaged_pdf")
            if document.page_count == 0:
                raise PreparationError("empty_document")
            if document.page_count > limits.max_pages:
                raise PreparationError("page_count_limit")
            scale = limits.dpi / 72
            matrix = pymupdf.Matrix(scale, scale)
            pages = []
            for page in document:
                rect = page.rect
                if (not all(math.isfinite(value) for value in rect)
                        or rect.width <= 0 or rect.height <= 0):
                    raise PreparationError("invalid_page_geometry")
                if math.ceil(rect.width * scale) * math.ceil(rect.height * scale) > limits.max_page_pixels:
                    raise PreparationError("page_pixel_limit")
                bounds = (rect * matrix).irect
                if bounds.width < 1 or bounds.height < 1:
                    raise PreparationError("invalid_page_geometry")
                if bounds.width * bounds.height > limits.max_page_pixels:
                    raise PreparationError("page_pixel_limit")
                pages.append(PageGeometry(bounds.width, bounds.height, rect.width,
                                          rect.height, page.rotation))
        except (RuntimeError, ValueError, OverflowError) as exc:
            raise PreparationError("invalid_pdf") from exc
        yield ValidatedPdf(document, tuple(pages), limits.dpi, hashlib.sha256(data).hexdigest())
