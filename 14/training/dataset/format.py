import hashlib
import json
import math
from pathlib import Path

import yaml

from training.annotation.validation import yolo_line
from training.dataset.splitting import SPLITS


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pixel_sha256(width, height, rgb):
    digest = hashlib.sha256(f"{width}x{height}:".encode())
    digest.update(rgb)
    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def read_rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line]


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def verify_checksums(root, manifest):
    covered = set()
    root = root.resolve()
    for line in manifest.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        path = (root / name).resolve()
        if not path.is_relative_to(root) or name in covered or sha256(path) != digest:
            raise ValueError("Invalid checksum or unexpected checksum entry")
        covered.add(name)
    if covered != {p.relative_to(root).as_posix() for p in root.rglob("*")
                   if p.is_file() and p.resolve() != manifest.resolve()}:
        raise ValueError("Checksum manifest does not cover every file")
    return len(covered)


def checksum_files(root):
    manifest = root / "checksums.sha256"
    manifest.write_text("".join(f"{sha256(p)}  {p.relative_to(root).as_posix()}\n"
                                for p in sorted(root.rglob("*")) if p.is_file() and p != manifest),
                        encoding="ascii")
    return manifest


def validate_yolo(lines, fields, width, height, class_names):
    max_error = 0.0
    for line, field in zip(lines, fields, strict=True):
        label, *values = line.split()
        index = int(label)
        x, y, w, h = coords = list(map(float, values))
        if (not 0 <= index < len(class_names) or index != field["class_id"]
                or class_names[index] != field["class_name"]
                or not all(math.isfinite(v) for v in coords) or min(w, h) <= 0):
            raise ValueError("Invalid YOLO class or box")
        edges = (x - w / 2, y - h / 2, x + w / 2, y + h / 2)
        if min(edges) < -1e-8 or max(edges) > 1 + 1e-8:
            raise ValueError("YOLO box outside image")
        actual = (edges[0]*width, edges[1]*height, edges[2]*width, edges[3]*height)
        errors = [abs(a-b) for a, b in zip(actual, field["bbox_xyxy"], strict=True)]
        if max(errors) > max(width, height) * 1.1e-8:
            raise ValueError("YOLO box differs from canonical annotation")
        max_error = max(max_error, *errors)
    return max_error


def validate_lineage(pages):
    assignments = {}
    seen = set()
    for page in pages:
        split = page["split"]
        if split not in SPLITS or (split != "train" and page["origin"] != "real"):
            raise ValueError("Invalid page origin or partition")
        if page["sample_id"] in seen:
            raise ValueError("Duplicate sample identifier")
        seen.add(page["sample_id"])
        for key in ("document", "group", "image_sha256", "pixel_sha256", "source_document"):
            value = page.get(key)
            if value and assignments.setdefault((key if key != "source_document" else "document", value), split) != split:
                raise ValueError("Shared lineage or image across partitions")


def data_config(root, class_names):
    config = {split: f"images/{split}" for split in SPLITS}
    config["names"] = dict(enumerate(class_names))
    (root / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")


def write_yolo(path, page):
    width, height = page["width"], page["height"]
    path.write_text("".join(yolo_line(field, width, height) + "\n" for field in page["fields"]), encoding="ascii")


def validate_files(root, pages, class_names, splits=None):
    validate_lineage(pages)
    expected_images, expected_labels = set(), set()
    for page in pages:
        image, label = Path(page["image"]), Path(page["label"])
        if (page["split"] not in (SPLITS if splits is None else splits) or image.parent != Path("images", page["split"])
                or label.parent != Path("labels", page["split"])):
            raise ValueError("Image or label outside its partition")
        if image.stem != label.stem or sha256(root / image) != page["image_sha256"]:
            raise ValueError("Image does not match manifest")
        if image in expected_images or label in expected_labels:
            raise ValueError("Repeated image or label path")
        expected_images.add(image)
        expected_labels.add(label)
        validate_yolo((root / label).read_text(encoding="utf-8").splitlines(),
                      page["fields"], page["width"], page["height"], class_names)
    def files(folder, pattern):
        bases = (root / folder,) if splits is None else (root / folder / split for split in splits)
        return {p.relative_to(root) for base in bases for p in base.rglob(pattern)}

    if expected_images != files("images", "*.png") or expected_labels != files("labels", "*.txt"):
        raise ValueError("Extra or missing image/label files")


def write_indexes(root, pages):
    write_rows(root / "manifest.jsonl", ({k: v for k, v in p.items() if k != "fields"} for p in pages))
    for split in SPLITS:
        subset = [p for p in pages if p["split"] == split]
        write_rows(root / "ocr" / (split + ".jsonl"),
                   ({"sample_id": p["sample_id"], "image": p["image"], **f}
                    for p in subset for f in p["fields"]))
        write_rows(root / "page_classification" / (split + ".jsonl"),
                   ({key: p[key] for key in ("sample_id", "image", "page_type", "review_notes")} for p in subset))
