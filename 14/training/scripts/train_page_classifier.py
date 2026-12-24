import argparse
from collections import Counter
import json
from pathlib import Path
import tempfile

import cv2

from app.ml.page_classifier import fit_svm
from app.ml.page_model import (DATASET_ID, METADATA_NAME, MODEL_VERSION, SEED, SVM_C, WEIGHTS_NAME,
                               approved_features, approved_parameters, load_page_model, model_sha256)
from training.dataset.format import read_json, write_json
from training.scripts.evaluate_page_classification import decoded, load_development_rows


def train(dataset: Path, output: Path):
    source_files = ("manifest.jsonl", "split_manifest.json", "page_classification/train.jsonl")
    checksums = {}
    for line in (dataset / "checksums.sha256").read_text(encoding="ascii").splitlines():
        digest, name = line.split("  ", 1)
        if name in checksums:
            raise ValueError("Duplicate dataset checksum entry")
        checksums[name] = digest
    for name in source_files:
        if model_sha256(dataset / name) != checksums.get(name):
            raise ValueError("Training metadata checksum mismatch")
    split = read_json(dataset / "split_manifest.json")
    rows = load_development_rows(dataset, ("train",))
    documents = {row["document"] for row in rows}
    groups = {row["group"] for row in rows}
    labels = [row["page_type"] for row in rows]
    if (dataset.name != DATASET_ID or split["seed"] != SEED or len(documents) != 5 or len(groups) != 5
            or Counter(labels) != {"front": 15, "back": 15}
            or documents != {doc for doc, value in split["documents"].items() if value["split"] == "train"}
            or any(split["documents"][row["document"]] != {"split": "train", "group": row["group"]}
                   or checksums.get(row["image"]) != row["image_sha256"] for row in rows)):
        raise ValueError("Training data does not match the approved dataset")
    cv2.setNumThreads(1)
    cv2.setRNGSeed(SEED)
    features = approved_features()
    model = fit_svm([features.extract(decoded(row)) for row in rows], labels, SVM_C)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".page-model-", dir=output.parent) as temp:
        staged = Path(temp) / "bundle"
        staged.mkdir()
        weights = staged / WEIGHTS_NAME
        model.save(str(weights))
        meta = {
            "schema_version": 1, "model_version": MODEL_VERSION, "dataset_id": DATASET_ID,
            "seed": SEED, "opencv_version": cv2.__version__, "opencv_threads": 1,
            "parameters": approved_parameters(), "model_sha256": model_sha256(weights),
            "training_data": {
                "split": "train", "origin": "real_original_rgb_png",
                "source_export": split["source_export"],
                "source_export_checksum_sha256": split["source_checksum"],
                "documents": len(documents), "groups": len(groups), "pages": len(rows),
                "page_types": dict(Counter(labels)),
                "dataset_index_sha256": {name: checksums[name] for name in source_files},
            },
        }
        write_json(staged / METADATA_NAME, meta)
        load_page_model(staged)
        if not output.exists():
            staged.rename(output)
        elif ((output / WEIGHTS_NAME).exists() or not (output / METADATA_NAME).is_file()
              or read_json(output / METADATA_NAME) != meta):
            raise ValueError("Destination exists and is not the matching bundle with missing weights")
        else:
            weights.rename(output / WEIGHTS_NAME)
    return meta


def main():
    parser = argparse.ArgumentParser(description="Train or restore the fixed train-only page classifier")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        meta = train(args.dataset, args.output)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Page classifier training failed: {type(exc).__name__}\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
