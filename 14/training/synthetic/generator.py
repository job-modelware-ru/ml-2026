import argparse
import json
from pathlib import Path
import random
import tempfile

from PIL import Image

from training.dataset.format import (checksum_files, pixel_sha256, read_json, sha256, validate_files,
                                     verify_checksums, write_indexes, write_json, write_yolo)
from training.dataset.splitting import metrics
from training.synthetic.augmentations import augment
from training.synthetic.field_values import field_values
from training.synthetic.rendering import render_page
from training.synthetic.review import write_report


PAGE_TYPES = ("front", "back")


def generate_pages(schema, seed, documents, augment_every=0, error=None):
    class_ids = {row["name"]: row["id"] for row in schema["classes"]}
    if sorted(class_ids.values()) != list(range(10)):
        raise ValueError("Unexpected class identifiers")
    rng = random.Random(seed)
    for index in range(documents):
        document = f"synthetic-{seed}-{index+1:04d}"
        document_seed = rng.getrandbits(64)
        document_rng = random.Random(document_seed)
        values = field_values(document_rng, index, error)
        for side in PAGE_TYPES:
            page_seed = document_rng.getrandbits(64)
            page_rng = random.Random(page_seed)
            pixels, fields = render_page(values, side, class_ids, page_rng)
            augmentation = None
            if augment_every and index % augment_every == 0:
                pixels, fields, augmentation = augment(pixels, fields, page_rng)
            height, width = pixels.shape[:2]
            identity = f"{document}-{side}"
            yield pixels, {
                "sample_id": identity, "document": document, "source_document": document,
                "group": document, "origin": "synthetic", "split": "train", "page_type": side,
                "seed": seed, "document_seed": document_seed, "page_seed": page_seed,
                "augmentation": augmentation, "business_error": error, "generator_version": 1,
                "width": width, "height": height, "review_notes": [], "fields": fields,
            }


def generate(output, schema, seed, documents, augment_every=0, error=None):
    if output.exists():
        raise ValueError("Synthetic dataset version already exists")
    if documents < 1 or augment_every < 0:
        raise ValueError("Invalid pilot generation options")
    pages = []
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".pilot-", dir=output.parent) as temp:
        staged = Path(temp) / "pilot"
        for dirname in ("images/train", "labels/train", "ocr", "page_classification"):
            (staged / dirname).mkdir(parents=True)
        for pixels, page in generate_pages(schema, seed, documents, augment_every, error):
            name = page["sample_id"]
            page["image"] = f"images/train/{name}.png"
            page["label"] = f"labels/train/{name}.txt"
            path = staged / page["image"]
            Image.fromarray(pixels).save(path)
            page["image_sha256"] = sha256(path)
            page["pixel_sha256"] = pixel_sha256(page["width"], page["height"], pixels.tobytes())
            write_yolo(staged / page["label"], page)
            pages.append(page)
        validate_files(staged, pages, [c["name"] for c in schema["classes"]])
        write_indexes(staged, pages)
        stats = {"seed": seed, "augmented": sum(bool(p["augmentation"]) for p in pages),
                 "business_error": error, **metrics(pages)}
        write_json(staged / "statistics.json", stats)
        write_report(staged, pages)
        verify_checksums(staged, checksum_files(staged))
        staged.rename(output)
    return stats


def main():
    parser = argparse.ArgumentParser(description="Generate an isolated synthetic waybill dataset")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--schema", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--documents", type=int, default=10)
    parser.add_argument("--augment-every", type=int, default=0)
    parser.add_argument("--error", choices=("distance_mismatch", "hours_mismatch", "odometer_reversed"))
    args = parser.parse_args()
    result = generate(args.output, read_json(args.schema), args.seed, args.documents,
                      args.augment_every, args.error)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
