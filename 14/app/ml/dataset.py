from collections import Counter
from dataclasses import asdict
import fcntl
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import tempfile
import time

import cv2
import numpy as np
import pymupdf

from app.ml.document_cropper import document_crop
from app.ml.exceptions import PreparationError
from app.ml.pdf_renderer import render_pages
from app.ml.pdf_validator import quiet_pdf_diagnostics, validate_pdf
from app.ml.preparation_config import PREPROCESSING_VERSION, PreparationConfig
from app.ml.preprocessing import prepare_variant, translate
from app.ml.quality import page_quality


def pdf_files(root: Path):
    def on_error(_error):
        raise PreparationError("input_scan_error")

    for directory, subdirectories, files in os.walk(root, onerror=on_error):
        subdirectories.sort()
        for filename in sorted(files):
            path = Path(directory) / filename
            if path.suffix.lower() == ".pdf" and not path.is_symlink() and path.is_file():
                yield path


def file_sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def json_bytes(value) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode()


def atomic_write(path: Path, payload: bytes):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".write-", delete=False) as handle:
        temp = Path(handle.name)
        try:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def config_hash(config: PreparationConfig) -> str:
    payload = {
        "config": asdict(config), "preprocessing_version": PREPROCESSING_VERSION,
        "pymupdf": pymupdf.VersionBind, "opencv": cv2.__version__, "numpy": np.__version__,
    }
    return hashlib.sha256(json_bytes(payload)).hexdigest()


def _save_png(path: Path, image: np.ndarray) -> str:
    pixels = cv2.cvtColor(image, cv2.COLOR_RGB2BGR) if image.ndim == 3 else image
    ok, encoded = cv2.imencode(".png", pixels)
    if not ok:
        raise PreparationError("png_encode_error")
    path.write_bytes(encoded.tobytes())
    return file_sha256(path)


def _mapping(matrix: np.ndarray):
    return {"from_original": matrix.tolist(), "to_original": np.linalg.inv(matrix).tolist()}


def _page_record(page, pdf, config, digest, fingerprint, staged: Path, published: Path, root: Path):
    filename = f"{page.number:04d}.png"
    original = staged / "original" / filename
    page.save_png(original)
    rgb = page.rgb
    crop = document_crop(rgb, config.crop)
    crop_matrix = None
    transformed = rgb
    artifact_paths = {}
    if crop.applied:
        left, top, right, bottom = crop.bbox
        transformed = rgb[top:bottom, left:right]
        crop_matrix = translate(-left, -top)
        artifact_paths = {
            "cropped_image_path": (published / "cropped" / filename).relative_to(root).as_posix(),
            "cropped_image_sha256": _save_png(staged / "cropped" / filename, transformed),
        }

    variant_matrix = None
    warnings = []
    if config.image.enabled:
        variant, matrix, warnings = prepare_variant(transformed, config.image, config.pdf.max_page_pixels)
        variant_matrix = matrix if crop_matrix is None else matrix @ crop_matrix
        artifact_paths.update({
            "preprocessed_image_path": (published / "preprocessed" / filename).relative_to(root).as_posix(),
            "preprocessed_image_sha256": _save_png(staged / "preprocessed" / filename, variant),
            "preprocessed_image_size": [variant.shape[1], variant.shape[0]],
        })

    quality = page_quality(rgb, crop.area_fraction, config.quality)
    quality["warnings"].extend(warnings)
    if config.crop.enabled and not crop.applied:
        quality["warnings"].append("crop_fallback")
    return {
        "source_document_id": "pdf-" + digest,
        "source_sha256": digest,
        "page_number": page.number,
        "page_count": len(pdf.pages),
        "page_type": "unknown",
        "original_image_path": (published / "original" / filename).relative_to(root).as_posix(),
        "original_image_sha256": file_sha256(original),
        "cropped_image_path": None,
        "cropped_image_sha256": None,
        "crop_bbox": list(crop.bbox),
        "crop_status": crop.status,
        "preprocessed_image_path": None,
        "preprocessed_image_sha256": None,
        "width": page.geometry.width,
        "height": page.geometry.height,
        "dpi": pdf.dpi,
        "rotation": page.geometry.rotation,
        "coordinate_transform": {
            "original": _mapping(np.eye(3)),
            "cropped": None if crop_matrix is None else _mapping(crop_matrix),
            "preprocessed": None if variant_matrix is None else _mapping(variant_matrix),
        },
        "quality_metrics": quality,
        "preprocessing_version": PREPROCESSING_VERSION,
        "processing_config_hash": fingerprint,
        **artifact_paths,
    }


def _directory(path: Path):
    if path.is_symlink():
        raise PreparationError("unsafe_output_path")
    path.mkdir(exist_ok=True)
    return path


def _cached_records(target: Path, root: Path, digest: str, fingerprint: str):
    try:
        records = json.loads((target / "metadata.json").read_bytes())
        if not isinstance(records, list) or not records:
            return None
        for number, record in enumerate(records, 1):
            if (record["source_sha256"], record["processing_config_hash"], record["page_number"],
                    record["page_count"]) != (digest, fingerprint, number, len(records)):
                return None
            for kind, prefix in (("original", "original"), ("cropped", "cropped"),
                                 ("preprocessed", "preprocessed")):
                pathname = record[f"{prefix}_image_path"]
                if pathname is None and kind != "original":
                    continue
                actual = target / kind / f"{number:04d}.png"
                if (pathname != actual.relative_to(root).as_posix() or actual.is_symlink()
                        or actual.parent.is_symlink()
                        or file_sha256(actual) != record[f"{prefix}_image_sha256"]):
                    return None
    except (OSError, ValueError, TypeError, KeyError):
        return None
    return records


def _prepare_document(source, root, digest, fingerprint, config, overwrite):
    parent = _directory(_directory(root / "documents") / ("pdf-" + digest))
    target, backup = parent / fingerprint, parent / f".previous-{fingerprint}"
    for path in (target, backup):
        if path.is_symlink() or (path.exists() and not path.is_dir()):
            raise PreparationError("unsafe_output_path")
    if backup.exists():
        if target.exists():
            shutil.rmtree(backup)
        else:
            backup.rename(target)
    # A previous interrupted writer can leave only private staging directories.
    for abandoned in parent.glob(f".work-{fingerprint}-*"):
        if abandoned.is_dir() and not abandoned.is_symlink():
            shutil.rmtree(abandoned)
    if target.exists() and not overwrite:
        cached = _cached_records(target, root, digest, fingerprint)
        if cached is not None:
            return "cached", cached

    with tempfile.TemporaryDirectory(dir=parent, prefix=f".work-{fingerprint}-") as directory:
        staged = Path(directory)
        (staged / "original").mkdir()
        if config.crop.enabled:
            (staged / "cropped").mkdir()
        if config.image.enabled:
            (staged / "preprocessed").mkdir()
        records = []
        with validate_pdf(source, config.pdf) as pdf:
            if pdf.source_sha256 != digest:
                raise PreparationError("source_changed")
            for page in render_pages(pdf):
                records.append(_page_record(page, pdf, config, digest, fingerprint, staged, target, root))
                del page
        atomic_write(staged / "metadata.json", json_bytes(records))
        if target.exists():
            target.rename(backup)
        try:
            staged.rename(target)
        except OSError:
            if backup.exists():
                backup.rename(target)
            raise
        if backup.exists():
            shutil.rmtree(backup)
    return "prepared", records


def _batch(input_root, output_root, config, *, dry_run, overwrite):
    start, cpu_start = time.monotonic(), time.process_time()
    fingerprint = config_hash(config)
    counts, errors = Counter(), Counter()
    seen, pages, documents = set(), [], []
    source_bytes = 0
    validated_pages = 0
    for source in pdf_files(input_root):
        counts["input_files"] += 1
        digest = None
        try:
            source_bytes += source.stat().st_size
            digest = file_sha256(source)
            if digest in seen:
                counts["duplicates"] += 1
                continue
            seen.add(digest)
            if dry_run:
                with validate_pdf(source, config.pdf) as pdf:
                    if pdf.source_sha256 != digest:
                        raise PreparationError("source_changed")
                    validated_pages += len(pdf.pages)
                status, records = "validated", []
            else:
                status, records = _prepare_document(source, output_root, digest, fingerprint, config, overwrite)
            counts[status] += 1
            pages.extend(records)
            documents.append({"source_document_id": "pdf-" + digest, "status": status})
        except (PreparationError, OSError, cv2.error, RuntimeError) as exc:
            code = exc.code if isinstance(exc, PreparationError) else (
                "io_error" if isinstance(exc, OSError) else "processing_error")
            errors[code] += 1
            documents.append({"source_document_id": None if digest is None else "pdf-" + digest,
                              "status": "error", "error": code})
    pages.sort(key=lambda record: (record["source_document_id"], record["page_number"]))
    documents.sort(key=lambda record: record["source_document_id"] or "")
    manifest = b"".join(json_bytes(record) for record in pages)
    report = {
        "input_files": counts["input_files"],
        "source_bytes": source_bytes,
        "unique_documents": len(seen),
        "duplicates": counts["duplicates"],
        "prepared_documents": counts["prepared"],
        "cached_documents": counts["cached"],
        "validated_documents": counts["validated"],
        "errors": sum(errors.values()),
        "error_codes": dict(errors),
        "pages": validated_pages if dry_run else len(pages),
        "cropped_pages": sum(row["cropped_image_path"] is not None for row in pages),
        "crop_status": dict(Counter(row["crop_status"] for row in pages)),
        "dry_run": dry_run,
        "documents": documents,
        "preprocessing_version": PREPROCESSING_VERSION,
        "processing_config_hash": fingerprint,
        "manifest_sha256": hashlib.sha256(manifest).hexdigest(),
        "wall_seconds": round(time.monotonic() - start, 3),
        "cpu_seconds": round(time.process_time() - cpu_start, 3),
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
    }
    if not dry_run:
        atomic_write(output_root / "manifest.jsonl", manifest)
        atomic_write(output_root / "processing_report.json", json_bytes(report))
    return report


def prepare_dataset(input_root: Path, output_root: Path, config: PreparationConfig, *,
                    dry_run: bool = False, overwrite: bool = False):
    quiet_pdf_diagnostics()
    input_root, output_root = input_root.resolve(), output_root.resolve()
    if not input_root.is_dir():
        raise PreparationError("input_directory_missing")
    if output_root.is_relative_to(input_root) or input_root.is_relative_to(output_root):
        raise PreparationError("overlapping_input_and_output")
    if dry_run:
        return _batch(input_root, output_root, config, dry_run=True, overwrite=False)

    output_root.mkdir(parents=True, exist_ok=True)
    with (output_root / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _batch(input_root, output_root, config, dry_run=False, overwrite=overwrite)
