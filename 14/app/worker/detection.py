from dataclasses import asdict
import json
import os
from pathlib import Path
import tempfile
from time import perf_counter

import cv2
import torch

from app.ml.detection_postprocessor import postprocess
from app.ml.exceptions import PreparationError
from app.ml.field_cropper import FieldCropper
from app.ml.field_detector import MODEL_VERSION, DetectionConfig, FieldDetector, PageDetections
from app.ml.page_classifier import PagePrediction
from app.ml.page_model import MODEL_VERSION as PAGE_MODEL_VERSION, PageModelError, load_page_model
from app.ml.pdf_renderer import render_page
from app.ml.pdf_validator import quiet_pdf_diagnostics, validate_pdf
from app.ml.preparation_config import PdfLimits
from app.ml.waybill_grouper import WaybillGrouper
from app.worker.pages import page_references


def configured_field_model_path():
    default = f"/srv/waybill/models/field-detection/{MODEL_VERSION}"
    return Path(os.environ.get("WAYBILL_FIELD_MODEL_DIR", default))


def cuda_weights(module):
    parameter = next(module.parameters(), None) if isinstance(module, torch.nn.Module) else None
    return parameter is not None and parameter.is_cuda


def load_models(page_directory, field_directory, htr_directory, config):
    detector = FieldDetector(field_directory, config)
    recognizer = None
    if htr_directory is not None:
        from app.ml.text_recognition import TextRecognizer

        recognizer = TextRecognizer(htr_directory)
    try:
        return detector, recognizer, load_page_model(page_directory), "ready"
    except PageModelError as exc:
        return detector, recognizer, None, exc.status


def detect_pdf(pdf_path: Path, page_model_directory: Path, field_model_directory: Path, output: Path,
               config: DetectionConfig = DetectionConfig(), cropper: FieldCropper = FieldCropper(),
               *, htr_directory: Path | None = None, validation_run=None, models=None, limits=None,
               keep_page_images=False):
    if output.exists():
        raise ValueError("Output directory already exists")
    started = perf_counter()
    quiet_pdf_diagnostics()
    cuda_available = torch.cuda.is_available()
    if cuda_available:
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(0)
    detector, recognizer, classifier, page_model_status = models or load_models(
        page_model_directory, field_model_directory, htr_directory, config)

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".field-detection-", dir=output.parent) as temp:
        rendered = Path(temp) / "rendered"
        rendered.mkdir()
        staged = Path(temp) / "output"
        (staged / "crops").mkdir(parents=True)
        with validate_pdf(pdf_path, limits or PdfLimits()) as pdf:
            refs = page_references(pdf)
            source_id = "pdf-" + pdf.source_sha256
            predictions = []
            render_errors = {}
            for i, ref in enumerate(refs):
                try:
                    page = render_page(pdf, i)
                    page.save_png(rendered / f"{i}.png")
                except PreparationError as exc:
                    render_errors[i] = exc.code
                    predictions.append(PagePrediction(source_id, ref.page_id, ref.page_index, "unknown",
                                                        "hog_svm", PAGE_MODEL_VERSION, warnings=(exc.code,)))
                    continue
                if classifier is not None:
                    predictions.append(classifier.classify(ref, page.rgb))
                else:
                    predictions.append(PagePrediction(source_id, ref.page_id, ref.page_index, "unknown",
                                                        "hog_svm", PAGE_MODEL_VERSION,
                                                        warnings=(f"page_model_{page_model_status}",)))
            groups = WaybillGrouper().group(source_id, predictions)
            pages = []
            for i, prediction in enumerate(predictions):
                page_started = perf_counter()
                original = None
                if i in render_errors:
                    result = PageDetections("render_error", [render_errors[i]])
                else:
                    bgr = cv2.imread(str(rendered / f"{i}.png"), cv2.IMREAD_COLOR)
                    if bgr is not None:
                        original = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    result = detector.detect(original, prediction)
                fields, notes = postprocess(prediction.page_type, result)
                crops = []
                recognitions = []
                for detection in result.detections:
                    filename = f"crops/p{prediction.page_index:04d}-{detection.detection_id.rsplit(':', 1)[-1]}.png"
                    crop_id = None
                    pixels = None
                    try:
                        pixels, metadata = cropper.crop(original, detection)
                        if not cv2.imwrite(str(staged / filename), cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)):
                            raise OSError("Crop write failed")
                    except (cv2.error, ValueError, OSError):
                        detection.warnings.append("crop_failed")
                    else:
                        crop = {**asdict(metadata), "image": filename}
                        if recognizer is not None:
                            crop_id = f"crop:{detection.detection_id}"
                            crop["crop_id"] = crop_id
                        crops.append(crop)
                    if recognizer is not None:
                        recognitions.append(asdict(recognizer.recognize(detection, crop_id, pixels)))
                pages.append({"classification": asdict(prediction), "detector_status": result.status,
                              "detections": [asdict(d) for d in result.detections], "fields": fields, "crops": crops,
                              "width": pdf.pages[i].width, "height": pdf.pages[i].height,
                              "warnings": result.warnings + notes, "detector_time_ms": result.processing_time_ms,
                              "detection_and_cropping_ms": (perf_counter()-page_started)*1000})
                if recognizer is not None:
                    pages[-1]["recognitions"] = recognitions
                    pages[-1]["detection_and_cropping_ms"] -= sum(
                        row["processing_time_ms"] + row["occupancy"]["processing_time_ms"] for row in recognitions)
                if keep_page_images:
                    pages[-1].update(image=f"pages/{i}.png" if i not in render_errors else None, dpi=pdf.dpi)
        if keep_page_images:
            rendered.rename(staged / "pages")
        report = {"source_document_id": source_id, "status": "experimental", "manual_review_required": True,
                  "page_model_status": page_model_status, "field_model_status": detector.status,
                  "model_version": MODEL_VERSION, "configuration": asdict(config), "padding": asdict(cropper),
                  "groups": [asdict(g) for g in groups], "pages": pages,
                  "processing_time_ms": (perf_counter()-started)*1000,
                  "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(0) if cuda_available else 0,
                  "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(0) if cuda_available else 0}
        if recognizer is not None:
            predictor = getattr(detector.model, "predictor", None)
            detection_net = getattr(getattr(predictor, "model", None), "model", None)
            detector_cuda = cuda_weights(detection_net)
            htr_cuda = cuda_weights(getattr(recognizer.backend, "model", None))
            report.update(text_model_status=recognizer.status, cuda_models_resident=htr_cuda and detector_cuda)
        (staged / "result.json").write_text(json.dumps(report, indent=2, allow_nan=False,
                                                      ensure_ascii=False)+"\n", encoding="utf-8")
        finalized = report
        if validation_run is not None:
            from app.worker.validation import encode

            finalized = validation_run(report)
            (staged / "validation.json").write_text(encode(finalized), encoding="utf-8")
        staged.rename(output)
    return finalized
