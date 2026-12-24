import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil
import tempfile

from PIL import Image

from training.annotation.validation import validate_tasks
from training.annotation.workflow import stable_key
from training.dataset.format import (checksum_files, data_config, pixel_sha256, read_json, read_rows, sha256,
                                     validate_files, validate_yolo, verify_checksums, write_indexes,
                                     write_json)
from training.dataset.splitting import SPLITS, choose_split, groups_for_pages, metrics


REVIEW_NOTES = {
    3: ["page_needs_review"],
    4: ["back_date_without_distance"],
    14: ["back_date_without_distance"],
    19: ["aabb_expansion", "aabb_neighbor_overlap"],
    21: ["aabb_expansion"],
    28: ["back_model_without_distance"],
    31: ["aabb_expansion"],
}


def audit(export, originals, processed, pdf_dir, schema):
    class_names = [c["name"] for c in schema["classes"]]
    if [c["id"] for c in schema["classes"]] != list(range(10)):
        raise ValueError("Unexpected class identifiers")
    checksummed = verify_checksums(export, export / "SHA256SUMS")
    canonical = read_json(export / "canonical.json")
    source_tasks = read_json(export / "label-studio-aabb.json")
    verified, issues = validate_tasks(source_tasks, schema, originals)
    if (canonical["classes"] != schema["classes"] or canonical["pages"] != verified
            or any(issue["severity"] == "error" for issue in issues)
            or issues != read_json(export / "validation-final.json")["issues"]):
        raise ValueError("Inconsistent annotation export")
    manifest_path = processed / "manifest.jsonl"
    if sha256(manifest_path) != read_json(processed / "processing_report.json")["manifest_sha256"]:
        raise ValueError("Processed manifest checksum mismatch")
    processed_rows = read_rows(manifest_path)
    inventory = {stable_key(p["source_sha256"], p["page_number"]): p for p in processed_rows}
    pdf_hashes = {sha256(p) for p in pdf_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".pdf"}
    if len(inventory) != len(processed_rows) or pdf_hashes != {row["source_sha256"] for row in inventory.values()}:
        raise ValueError("Processed pages do not match source PDFs")
    if set(inventory) != {p["source"]["task_key"] for p in verified} or len(inventory) != len(verified):
        raise ValueError("Processed pages and saved annotations are not bijective")
    page_data = read_rows(export / "pages.jsonl")
    metadata = {p["task_key"]: p for p in page_data}
    if set(metadata) != set(inventory) or len(metadata) != len(page_data):
        raise ValueError("Invalid classification metadata")
    ocr = defaultdict(list)
    for row in read_rows(export / "fields.jsonl"):
        ocr[row.pop("task_key")].append(row)
    if not set(ocr) <= set(inventory):
        raise ValueError("OCR contains an unknown page")
    if {p.stem for p in (export / "yolo").glob("*.txt")} != set(inventory):
        raise ValueError("YOLO labels do not cover the page inventory")
    pages = []
    max_error = 0.0
    for page in verified:
        source, annotation = page["source"], page["annotation"]
        key, task = source["task_key"], page["task_id"]
        truth = inventory[key]
        width, height = truth["width"], truth["height"]
        if (truth["source_document_id"], truth["page_count"], truth["original_image_sha256"]) != (
                source["source_document_id"], source["page_count"], source["image_sha256"]):
            raise ValueError("Original metadata mismatch")
        filename = originals / f"{key}.png"
        with Image.open(filename) as image:
            if image.mode != "RGB" or image.size != (width, height):
                raise ValueError("Unexpected original raster")
            pixels = pixel_sha256(width, height, image.tobytes())
        fields = annotation["fields"]
        if (ocr[key] != fields or metadata[key] != dict(source, page_type=annotation["page_type"],
                                                       needs_review=annotation["needs_review"])):
            raise ValueError("OCR or page metadata differs from canonical annotations")
        label = export / "yolo" / f"{key}.txt"
        max_error = max(max_error, validate_yolo(label.read_text().splitlines(), fields, width, height, class_names))
        notes = sorted(set(REVIEW_NOTES.get(task, []) + [i["code"] for i in issues if i["task_id"] == task]))
        pages.append({
            "sample_id": key, "task_id": task, "page_number": source["page_number"],
            "document": source["source_sha256"], "origin": "real",
            "page_type": annotation["page_type"], "fields": fields, "review_notes": notes,
            "width": width, "height": height, "image_sha256": source["image_sha256"],
            "pixel_sha256": pixels, "source_label": label, "source_image": filename,
        })
    if len({p["pixel_sha256"] for p in pages}) != len(pages):
        raise ValueError("Duplicate original image pixels")
    return pages, {"files_checksummed": checksummed, "max_yolo_error_px": max_error,
                   "validator_errors": 0, "validator_warnings": len(issues),
                   "dimensions": sorted({f'{p["width"]}x{p["height"]}' for p in pages})}


def build(export, originals, processed, pdf_dir, output, schema, seed, linked=()):
    if output.exists():
        raise ValueError("Dataset version already exists")
    names = [c["name"] for c in schema["classes"]]
    pages, audit_summary = audit(export, originals, processed, pdf_dir, schema)
    groups = groups_for_pages(pages, linked)
    split, alternatives = choose_split(groups, names, seed)
    assignments = {}
    for partition, batch in split.items():
        for group in batch:
            for page in groups[group]:
                assignments[page["document"]] = {"split": partition, "group": group}
                page.update(split=partition, group=group)
    statistics = {"audit": audit_summary, "groups": len(groups), "total": metrics(pages),
                  "split": {name: metrics([p for p in pages if p["split"] == name]) for name in SPLITS},
                  "alternatives": alternatives}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".dataset-", dir=output.parent) as temp:
        staged = Path(temp) / "dataset"
        for folder in ("metadata", "ocr", "page_classification",
                       *(f"{folder}/{s}" for folder in ("images", "labels") for s in SPLITS)):
            (staged / folder).mkdir(parents=True)
        for page in pages:
            page_id, part = page["sample_id"], page["split"]
            page["image"], page["label"] = f"images/{part}/{page_id}.png", f"labels/{part}/{page_id}.txt"
            shutil.copyfile(page.pop("source_image"), staged / page["image"])
            shutil.copyfile(page.pop("source_label"), staged / page["label"])
        validate_files(staged, pages, names)
        data_config(staged, names)
        write_indexes(staged, pages)
        write_json(staged / "statistics.json", statistics)
        write_json(staged / "split_manifest.json", {"seed": seed, "source_export": export.name,
                                                   "source_checksum": sha256(export / "SHA256SUMS"),
                                                   "documents": assignments})
        write_json(staged / "metadata/review.json", [
            {"task_id": p["task_id"], "split": p["split"], "notes": p["review_notes"]}
            for p in pages if p["review_notes"]])
        verify_checksums(staged, checksum_files(staged))
        staged.rename(output)
    return statistics


def main():
    parser = argparse.ArgumentParser(description="Build a versioned real waybill dataset")
    for name in ("export", "originals", "processed", "pdf-dir", "output", "schema"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--linked-documents", type=Path)
    parser.add_argument("--seed", type=int, default=20261202)
    args = parser.parse_args()
    linked = read_json(args.linked_documents) if args.linked_documents else ()
    result = build(args.export, args.originals, args.processed, args.pdf_dir, args.output,
                   read_json(args.schema), args.seed, linked)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
