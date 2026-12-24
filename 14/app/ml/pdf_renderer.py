from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pymupdf

from app.ml.exceptions import PreparationError
from app.ml.pdf_validator import PageGeometry, ValidatedPdf


@dataclass(frozen=True)
class RenderedPage:
    number: int
    geometry: PageGeometry
    pixmap: pymupdf.Pixmap

    @property
    def rgb(self) -> np.ndarray:
        return np.frombuffer(self.pixmap.samples_mv, dtype=np.uint8).reshape(
            self.pixmap.height, self.pixmap.width, 3
        )

    def save_png(self, path: Path):
        self.pixmap.save(str(path))


def render_page(pdf: ValidatedPdf, index: int):
    geometry = pdf.pages[index]
    try:
        pixmap = pdf.document[index].get_pixmap(
            dpi=pdf.dpi, colorspace=pymupdf.csRGB, alpha=False, annots=True
        )
    except (RuntimeError, ValueError) as exc:
        raise PreparationError("render_error") from exc
    if (pixmap.width, pixmap.height, pixmap.n) != (geometry.width, geometry.height, 3):
        raise PreparationError("unexpected_render_geometry")
    return RenderedPage(index + 1, geometry, pixmap)


def render_pages(pdf: ValidatedPdf):
    for index in range(len(pdf.pages)):
        yield render_page(pdf, index)
