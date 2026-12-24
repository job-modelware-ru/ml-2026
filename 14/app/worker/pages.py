from dataclasses import asdict
import hashlib
import os
from pathlib import Path

from app.ml.page_classifier import PagePrediction, PageReference
from app.ml.page_model import MODEL_VERSION, PageModelError, load_page_model
from app.ml.pdf_renderer import render_pages
from app.ml.pdf_validator import quiet_pdf_diagnostics, validate_pdf
from app.ml.preparation_config import PdfLimits
from app.ml.waybill_grouper import WaybillGrouper


def configured_page_model_path():
    default = f"/srv/waybill/models/page-classification/{MODEL_VERSION}"
    return Path(os.environ.get("WAYBILL_PAGE_MODEL_DIR", default))


def page_references(pdf):
    source_id = "pdf-" + pdf.source_sha256
    return [PageReference(source_id, hashlib.sha256(f"{pdf.source_sha256}:{i}".encode()).hexdigest(), i)
            for i in range(1, len(pdf.pages) + 1)]


def classify_pdf(path: Path, model_directory: Path):
    quiet_pdf_diagnostics()
    classifier = None
    try:
        classifier = load_page_model(model_directory)
        status = "ready"
    except PageModelError as exc:
        status = exc.status

    with validate_pdf(path, PdfLimits()) as pdf:
        source_id = "pdf-" + pdf.source_sha256
        references = page_references(pdf)
        if classifier is not None:
            predictions = [classifier.classify(ref, page.rgb)
                           for ref, page in zip(references, render_pages(pdf), strict=True)]
        else:
            predictions = [PagePrediction(source_id, ref.page_id, ref.page_index, "unknown", "hog_svm",
                                          MODEL_VERSION, warnings=(f"page_model_{status}",))
                           for ref in references]
    groups = WaybillGrouper().group(source_id, predictions)
    return {"source_document_id": source_id, "page_model_status": status,
            "pages": [asdict(page) for page in predictions], "groups": [asdict(group) for group in groups]}
