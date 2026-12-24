from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import mean

from app.ml.dataset import file_sha256, pdf_files
from app.ml.exceptions import PreparationError
from app.ml.pdf_validator import quiet_pdf_diagnostics, validate_pdf
from app.ml.preparation_config import PdfLimits


def _summary(values):
    return (
        {"min": min(values), "max": max(values), "mean": round(mean(values), 3)}
        if values else None
    )


def inspect_sources(root: Path, limits: PdfLimits):
    quiet_pdf_diagnostics()
    if not root.is_dir():
        raise PreparationError("input_directory_missing")
    sizes, seen = [], set()
    dimensions, orientations, rotations, image_info, errors = (
        Counter(), Counter(), Counter(), Counter(), Counter())
    input_files = duplicates = pages = text_pages = valid_documents = 0
    for path in pdf_files(root):
        input_files += 1
        try:
            sizes.append(path.stat().st_size)
            digest = file_sha256(path)
            if digest in seen:
                duplicates += 1
                continue
            seen.add(digest)
            inspected_pages = []
            with validate_pdf(path, limits) as pdf:
                if pdf.source_sha256 != digest:
                    raise PreparationError("source_changed")
                for page, geometry in zip(pdf.document, pdf.pages, strict=True):
                    width, height = round(geometry.width_pt, 2), round(geometry.height_pt, 2)
                    orientation = "landscape" if width > height else "portrait" if width < height else "square"
                    images = [(item["width"], item["height"], item["bpc"], item["colorspace"],
                               item["xres"], item["yres"]) for item in page.get_image_info()]
                    inspected_pages.append((width, height, orientation, geometry.rotation,
                                            bool(page.get_text().strip()), images))
            valid_documents += 1
            for width, height, orientation, rotation, has_text, images in inspected_pages:
                pages += 1
                text_pages += has_text
                dimensions[f"{width:g}x{height:g}"] += 1
                orientations[orientation] += 1
                rotations[str(rotation)] += 1
                image_info.update(images)
        except (OSError, PreparationError, RuntimeError, ValueError) as exc:
            errors[getattr(exc, "code", "source_inspection_error")] += 1
    return {
        "input_files": input_files,
        "unique_documents": len(seen),
        "valid_documents": valid_documents,
        "duplicates": duplicates,
        "errors": sum(errors.values()),
        "error_codes": dict(errors),
        "source_bytes": sum(sizes),
        "file_size_distribution_bytes": {str(size): count for size, count in sorted(Counter(sizes).items())},
        "pages": pages,
        "page_sizes_pt": dict(dimensions),
        "orientations": dict(orientations),
        "rotations": dict(rotations),
        "pages_with_text_layer": text_pages,
        "pages_without_text_layer": pages - text_pages,
        "embedded_image_occurrences": sum(image_info.values()),
        "embedded_image_characteristics": [
            {"width": w, "height": h, "bits_per_component": bits, "color_components": color,
             "declared_xres": xres, "declared_yres": yres, "occurrences": count}
            for (w, h, bits, color, xres, yres), count in sorted(image_info.items())
        ],
    }


def inspect_processed(root: Path):
    report_path, manifest_path = root / "processing_report.json", root / "manifest.jsonl"
    if not report_path.exists() and not manifest_path.exists():
        return None
    try:
        report = json.loads(report_path.read_bytes())
        manifest = manifest_path.read_bytes()
        if hashlib.sha256(manifest).hexdigest() != report["manifest_sha256"]:
            raise PreparationError("inconsistent_output")
        pages = [json.loads(row) for row in manifest.splitlines()]
        sizes = Counter(f'{row["width"]}x{row["height"]}' for row in pages)
        warnings = Counter(warning for row in pages for warning in row["quality_metrics"]["warnings"])
        quality = {}
        for metric in ("brightness_mean", "brightness_std", "laplacian_variance", "skew_degrees",
                       "document_area_fraction", "pixel_count"):
            values = [row["quality_metrics"][metric] for row in pages
                      if row["quality_metrics"][metric] is not None]
            quality[metric] = _summary(values)
        total_bytes, current_bytes = 0, 0
        for path in root.rglob("*"):
            if not path.is_symlink() and path.is_file():
                total_bytes += path.stat().st_size
        current_paths = {row[key] for row in pages
                         for key in ("original_image_path", "cropped_image_path", "preprocessed_image_path")
                         if row[key] is not None}
        for name in current_paths:
            candidate = (root / name).resolve()
            if not candidate.is_relative_to(root.resolve()):
                raise PreparationError("unsafe_output_path")
            current_bytes += candidate.stat().st_size
        return {
            "pages": len(pages),
            "image_sizes_px": dict(sizes),
            "quality": quality,
            "quality_warnings": dict(warnings),
            "report": {key: report[key] for key in ("input_files", "unique_documents", "duplicates",
                                                     "errors", "prepared_documents", "cached_documents",
                                                     "cropped_pages", "processing_config_hash")},
            "processed_bytes": total_bytes,
            "active_image_bytes": current_bytes,
        }
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise PreparationError("inconsistent_output") from exc
