from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import yaml

from training.dataset.format import (read_json, read_rows, sha256, validate_files, validate_lineage, verify_checksums)


RESOLUTIONS = (640, 1024, 1280, 1536)
CLASS_NAMES = ("doc_date", "vehicle_model", "vehicle_plate", "odometer_start", "odometer_end",
               "distance_km", "departure_time", "return_time", "working_hours", "driver_name")
SPLITS = ("train", "val", "test")


def development_checksums(root, manifest):
    verified = set()

    def sealed(path):
        return path.parts[:2] in {("images", "test"), ("labels", "test")} or path.as_posix() in {
            "ocr/test.jsonl", "page_classification/test.jsonl"}

    for line in manifest.read_text(encoding="ascii").splitlines():
        digest, name = line.split("  ", 1)
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Invalid development checksum path")
        if sealed(relative):
            continue
        path = (root / relative).resolve()
        if (not path.is_relative_to(root) or sealed(path.relative_to(root))
                or name in verified or sha256(path) != digest):
            raise ValueError("Invalid development checksum entry")
        verified.add(name)
    if len(verified) != 73:
        raise ValueError("Incomplete development checksum coverage")
    return len(verified)


def audit_dataset(root: Path, *, inspect_test=True):
    root = root.resolve()
    checksums = root / "checksums.sha256"
    count = verify_checksums(root, checksums) if inspect_test else development_checksums(root, checksums)
    if root.name != "waybill-v1":
        raise ValueError("Expected the real waybill-v1 dataset")
    config = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8"))
    expected = {"names": dict(enumerate(CLASS_NAMES)), **{split: f"images/{split}" for split in SPLITS}}
    if config != expected:
        raise ValueError("Unexpected YOLO dataset paths or class order")
    manifest = read_rows(root / "manifest.jsonl")
    if (Counter(row["split"] for row in manifest) != {"train": 30, "val": 2, "test": 2}
            or any(row["origin"] != "real" or (row["width"], row["height"]) != (3435, 2409)
                   for row in manifest)):
        raise ValueError("Unexpected dataset partitions or image metadata")
    assignments = read_json(root / "split_manifest.json")
    if (assignments["seed"] != 20261202
            or Counter(d["split"] for d in assignments["documents"].values()) != {"train": 5, "val": 1, "test": 1}
            or any(assignments["documents"][p["document"]] != {"split": p["split"], "group": p["group"]}
                   for p in manifest)):
        raise ValueError("Unexpected document assignments")
    transcribed, annotations = 0, 0
    active_splits = SPLITS if inspect_test else ("train", "val")
    validate_lineage(manifest)
    for split in active_splits:
        rows = [r for r in manifest if r["split"] == split]
        fields = defaultdict(list)
        paths = {r["sample_id"]: r["image"] for r in rows}
        for field in read_rows(root / "ocr" / f"{split}.jsonl"):
            key = field.pop("sample_id")
            if field.pop("image") != paths.get(key):
                raise ValueError("OCR index refers to a different image")
            annotations += 1
            transcribed += bool(field["transcription"])
            fields[key].append(field)
        for row in rows:
            row["fields"] = fields[row["sample_id"]]
    if (annotations, transcribed) != ((170, 155) if inspect_test else (160, 145)):
        raise ValueError("Unexpected annotation counts")
    validate_files(root, [r for r in manifest if r["split"] in active_splits], CLASS_NAMES,
                   None if inspect_test else active_splits)
    return manifest, {"dataset": root.name, "sha256_manifest": sha256(checksums), "checksummed_files": count,
                      "documents": len(assignments["documents"]), "splits": dict(Counter(r["split"] for r in manifest)),
                      "boxes": annotations, "transcriptions": transcribed, "split_seed": assignments["seed"]}


def trainval_config(root: Path):
    return {"path": str(root.resolve()), "train": "images/train", "val": "images/val",
            "names": dict(enumerate(CLASS_NAMES))}


def write_trainval_config(root: Path, destination: Path):
    destination.write_text(yaml.safe_dump(trainval_config(root), sort_keys=False), encoding="utf-8")


def _summary(sizes):
    return {dimension: {"min": min(values), "median": median(values), "max": max(values)}
            for dimension, values in zip(("width", "height", "area"), zip(*sizes), strict=True)}


def _cutoffs(sizes):
    return {str(t): {measure: {"count": c, "fraction": c / len(sizes)} for measure, c in (
        ("width", sum(w < t for w, _, _ in sizes)),
        ("height", sum(h < t for _, h, _ in sizes)),
        ("either", sum(min(w, h) < t for w, h, _ in sizes)),
    )} for t in (8, 16)}


def object_statistics(manifest):
    groups = defaultdict(list)
    for page in manifest:
        if page["split"] != "train":
            continue
        iw, ih = page["width"], page["height"]
        for field in page["fields"]:
            x0, y0, x1, y1 = field["bbox_xyxy"]
            groups[field["class_name"]].append((x1-x0, y1-y0, iw, ih))

    def report(sizes):
        pixels = [(w, h, w*h) for w, h, _, _ in sizes]
        relative = [(w/iw, h/ih, w*h/(iw*ih)) for w, h, iw, ih in sizes]
        scaled = {}
        for target in RESOLUTIONS:
            boxes = []
            for w, h, iw, ih in sizes:
                ratio = min(target/iw, target/ih)
                boxes.append((w*ratio, h*ratio, w*h*ratio**2))
            scaled[str(target)] = {"pixels": _summary(boxes), "below_px": _cutoffs(boxes)}
        return {"boxes": len(sizes), "original_px": _summary(pixels), "relative_to_image": _summary(relative),
                "letterbox": scaled}

    return {"by_class": {name: report(groups[name]) for name in CLASS_NAMES},
            "overall": report([r for group in groups.values() for r in group])}
