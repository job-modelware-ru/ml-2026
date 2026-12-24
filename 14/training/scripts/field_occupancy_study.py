import argparse
from pathlib import Path
from statistics import median

import cv2
import numpy as np

from training.dataset.format import read_json, write_json
from app.ml.field_occupancy import has_letters_or_digits
from training.scripts.htr_research import load_references
from training.scripts.ocr_baseline import image_rgb


def occupancy_features(rgb, text):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    dimensions = gray.shape
    r, g, b = np.moveaxis(rgb.astype(np.int16), -1, 0)
    blue = (b-r > 20) & (b-g > 10) & (gray < 220)
    dark_threshold = max(50, min(200, int(np.percentile(gray, 85))-38))
    dark = (gray < dark_threshold).astype(np.uint8)
    horizontal = cv2.morphologyEx(dark, cv2.MORPH_OPEN,
                                  np.ones((1, max(5, round(dimensions[1]*0.55))), np.uint8))
    vertical = cv2.morphologyEx(dark, cv2.MORPH_OPEN,
                                np.ones((max(5, round(dimensions[0]*0.70)), 1), np.uint8))
    residual = dark & ~(horizontal | vertical)

    def moderate_components(mask):
        area = mask.size
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        regions = stats[1:]
        sizes = regions[:, cv2.CC_STAT_AREA]
        widths = regions[:, cv2.CC_STAT_WIDTH]
        heights = regions[:, cv2.CC_STAT_HEIGHT]
        keep = ((sizes >= max(4, round(area*0.00015))) & (heights >= 3)
                & (widths < 0.9*dimensions[1]))
        return float(sizes[keep].sum()/area)

    return {"unicode": int(has_letters_or_digits(text)), "blue": float(np.mean(blue)),
            "components": moderate_components(dark), "without_lines": moderate_components(residual)}


def metrics(rows, is_filled):
    ee = ef = fe = ff = 0
    for row in rows:
        prediction = is_filled(row)
        if row["filled"]:
            ff += prediction
            fe += not prediction
        else:
            ef += prediction
            ee += not prediction
    recalls = (ee/(ee+ef), ff/(ff+fe))
    return {"matrix": [[ee, ef], [fe, ff]], "accuracy": (ee+ff)/len(rows),
            "balanced_accuracy": sum(recalls)/2,
            "empty_precision": ee/(ee+fe) if ee+fe else None, "empty_recall": recalls[0],
            "filled_precision": ff/(ff+ef) if ff+ef else None, "filled_recall": recalls[1],
            "false_empty": fe, "false_filled": ef}


def study(baseline, htr, output):
    samples = load_references(baseline)
    raw = read_json(htr / "predictions.json")["H3/beams1"]
    if set(raw) != {row["sample_id"] for row in samples}:
        raise ValueError("HTR predictions do not match the development crops")
    partitions = {"train": [], "val": []}
    for sample in samples:
        prediction = raw[sample["sample_id"]]
        if prediction["reference"] != sample["transcription"] or prediction["status"] not in {"ok", "empty"}:
            raise ValueError("Invalid reference prediction")
        rgb = image_rgb(baseline / sample["crop_path"])
        features = occupancy_features(rgb, prediction["text"])
        partitions[sample["split"]].append({"filled": sample["state"] == "filled", **features})
    train = partitions["train"]
    results = {}

    def evaluate(name, configs, predict):
        def rank(config):
            stats = metrics(train, lambda row: predict(row, config))
            return (stats["false_empty"], stats["false_filled"], config)

        chosen = min(configs, key=rank)
        results[name] = {"threshold": chosen, **{
            split: metrics(rows, lambda row: predict(row, chosen)) for split, rows in partitions.items()}}

    evaluate("A_unicode", [1], lambda row, _: row["unicode"] == 1)
    for name, feature in (("B_blue", "blue"), ("C_components", "components"),
                          ("D_line_suppression", "without_lines")):
        candidates = sorted({0.0, *(row[feature] for row in train)})
        evaluate(name, candidates, lambda row, cutoff: row[feature] >= cutoff)
    evaluate("E_unicode_or_visual", sorted({0.0, *(r["without_lines"] for r in train)}),
             lambda row, cutoff: bool(row["unicode"]) or row["without_lines"] >= cutoff)
    write_json(output, {"examples": {s: len(rows) for s, rows in partitions.items()}, "methods": results,
                       "feature_medians": {key: {state: median(r[key] for r in train if r["filled"] == filled)
                                                  for state, filled in (("empty", False), ("filled", True))}
                                           for key in ("blue", "components", "without_lines")}})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description="Study occupancy with saved HTR outputs")
    for name in ("baseline", "htr", "output"):
        cli.add_argument("--"+name, type=Path, required=True)
    args = cli.parse_args()
    study(args.baseline, args.htr, args.output)
