"""Replay held-open Train/Validation crops in isolated OCR benchmark containers."""

import argparse
from collections import Counter
from dataclasses import dataclass
from importlib.metadata import version
import json
from pathlib import Path
import resource
import subprocess
from time import perf_counter
from typing import Protocol


ENGINES = ("eslav", "cyrillic", "trocr", "kansallisarkisto", "easyocr")
VIEWS = ("manual_rgb", "manual_h3", "yolo_rgb", "yolo_h3")
SPLITS = ("train", "val")
PADDING = "0.04,0.08"
PADDLE_MODELS = {"eslav": "eslav_PP-OCRv5_mobile_rec", "cyrillic": "cyrillic_PP-OCRv5_mobile_rec"}
TROCR = "trocr-handwritten-cyrillic"


@dataclass(frozen=True)
class Recognition:
    text: str
    status: str
    score: float | None = None


class TextRecognizer(Protocol):
    """Experimental contract. The input is one uint8 RGB crop."""

    def recognize(self, rgb) -> Recognition: ...


class PaddleRecognizer:
    def __init__(self, models, name):
        import paddle
        from paddleocr import TextRecognition

        paddle.set_device("cpu")
        self.predictor = TextRecognition(model_name=name, model_dir=str(models / name), device="cpu",
                                         cpu_threads=4, enable_mkldnn=False)

    def recognize(self, rgb):
        row = self.predictor.predict(input=rgb[:, :, ::-1].copy(), batch_size=1)[0].json["res"]
        return Recognition(row["rec_text"], "ok" if row["rec_text"] else "empty", float(row["rec_score"]))


class TrOCRRecognizer:
    def __init__(self, models):
        import torch
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel

        directory = models / TROCR
        self.processor = TrOCRProcessor.from_pretrained(directory, local_files_only=True)
        self.model = VisionEncoderDecoderModel.from_pretrained(
            directory, local_files_only=True, use_safetensors=True, dtype=torch.float16,
        ).to("cuda").eval()
        self.torch = torch

    def recognize(self, rgb):
        from PIL import Image

        pixels = self.processor(images=Image.fromarray(rgb), return_tensors="pt").pixel_values
        with self.torch.inference_mode():
            generated = self.model.generate(
                pixels.to("cuda", dtype=self.torch.float16), num_beams=4, max_length=128, no_repeat_ngram_size=0,
            )
        text = self.processor.batch_decode(generated, skip_special_tokens=True,
                                           clean_up_tokenization_spaces=False)[0]
        return Recognition(text, "ok" if text else "empty")


class KansallisarkistoRecognizer:
    def __init__(self, models):
        import torch
        from app.ml.htr import HTR
        from training.scripts.htr_research import verify_bundle

        directory = models / "text-recognition" / "waybill-htr-v1"
        verify_bundle(directory)
        self.engine = HTR(directory)
        self.engine.move("cuda", torch.float16)

    def recognize(self, rgb):
        # H3 is already applied to the H3 input view.
        row = self.engine.recognize(rgb, "H0")
        return Recognition(row["text"], row["status"])


class EasyRecognizer:
    def __init__(self, models):
        from training.scripts.ocr_baseline import EasyOCRExperiment

        self.engine = EasyOCRExperiment(models)

    def recognize(self, rgb):
        row = self.engine.recognize(rgb, "recognize")
        return Recognition(row["text"], row["status"], row["confidence"])


def build_recognizer(engine, models) -> TextRecognizer:
    if engine in PADDLE_MODELS:
        return PaddleRecognizer(models, PADDLE_MODELS[engine])
    factories = {"trocr": TrOCRRecognizer, "kansallisarkisto": KansallisarkistoRecognizer,
                 "easyocr": EasyRecognizer}
    return factories[engine](models)


def read(path):
    return json.loads(path.read_bytes())


def dump(path, value):
    pending = path.with_suffix(".partial")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def prepare(baseline, output):
    import numpy as np
    from app.ml.htr import prepare as enhance
    from training.scripts.htr_research import checked_crop, load_references, validate_detector_replay
    from training.scripts.ocr_baseline import image_rgb, save_image

    references = load_references(baseline)
    with_detections = read(baseline / "detected.json")
    validate_detector_replay(with_detections)
    pages = with_detections[PADDING]
    crops = []

    def register(key, split, kind, path, class_name):
        source = checked_crop(baseline, split, path, "reference" if kind == "manual" else "predicted")
        rgb = image_rgb(source)
        for variant, image in (("rgb", rgb), ("h3", np.array(enhance(rgb, "H3")))):
            relative = f"inputs/{kind}_{variant}/{key}.png"
            save_image(output / relative, image)
            crops.append({"id": key, "split": split, "view": f"{kind}_{variant}", "file": relative,
                          "class_name": class_name})

    for row in references:
        register(row["sample_id"], row["split"], "manual", row["crop_path"], row["class_name"])
    comparisons = []
    for index, page in enumerate(pages):
        keys = {}
        for offset, (detection_id, row) in enumerate(page["detections"].items()):
            key = f"p{index:02d}-{offset:03d}"
            keys[detection_id] = key
            register(key, page["split"], "yolo", row["crop_path"], row["class_name"])
        for group, comparison in page["comparisons"].items():
            pairs = [{"id": keys[pair["detection_id"]], "sample_id": pair["sample_id"]}
                     for pair in comparison["pairs"]]
            comparisons.append({"split": page["split"], "group": group, "pairs": pairs, "misses": comparison["misses"]})
    dump(output / "inputs.json", crops)
    dump(output / "evaluation.json", {
        "references": {s["sample_id"]: {k: s[k] for k in ("split", "class_name", "transcription")} for s in references},
        "comparisons": comparisons,
    })
    print("Crops by split and input variant", sorted(Counter((s["split"], s["view"]) for s in crops).items()))


def board_memory():
    command = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    return int(subprocess.check_output(command, text=True).splitlines()[0])


def run(output, engine, models):
    import cv2

    cv2.setNumThreads(1)
    crops = read(output / "inputs.json")
    if {s["split"] for s in crops} != set(SPLITS):
        raise ValueError("Unexpected recognition cohorts")
    torch = None
    if engine not in PADDLE_MODELS:
        import torch

        torch.set_num_threads(2)
        torch.cuda.reset_peak_memory_stats()
    before = board_memory() if torch else None
    telemetry = output / f"{engine}-gpu.csv"
    started = perf_counter()
    with telemetry.open("w", encoding="utf-8") as file:
        monitor = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "--loop-ms=100"],
            stdout=file, stderr=subprocess.DEVNULL,
        ) if torch else None
        try:
            recognizer = build_recognizer(engine, models)
            initialization = perf_counter() - started
            predictions = {view: {} for view in VIEWS}
            failures = Counter()
            for index, sample in enumerate(crops):
                image = cv2.imread(str(output / sample["file"]))
                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                step = perf_counter()
                try:
                    result = recognizer.recognize(rgb)
                    if torch:
                        torch.cuda.synchronize()
                except Exception as error:
                    failures[type(error).__name__] += 1
                    result = Recognition("", "error")
                if index == 0 and result.status not in {"ok", "empty"}:
                    raise RuntimeError(f"{engine} preflight failed: {result.status}, {dict(failures)}")
                row = {"text": result.text, "status": result.status, "engine_score": result.score,
                       "time_ms": (perf_counter() - step) * 1000}
                predictions[sample["view"]][sample["id"]] = row
                if (index + 1) % 200 == 0:
                    print(f"{engine}: {index + 1}/{len(crops)} crops", flush=True)
            wall_time = perf_counter() - started
        finally:
            if monitor:
                monitor.terminate()
                monitor.wait(timeout=5)

    devices = [int(s) for s in telemetry.read_text().splitlines() if s.strip().isdigit()] if torch else []
    packages = ("torch", "transformers") if engine in {"trocr", "kansallisarkisto"} else (
        ("torch", "easyocr") if engine == "easyocr" else ("paddleocr", "paddlex", "paddlepaddle"))
    stats = {
        "device": "cuda:0" if torch else "cpu", "versions": {p: version(p) for p in packages},
        "opencv": cv2.__version__, "initialization_s": initialization, "wall_time_s": wall_time,
        "peak_ram_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "peak_gpu_board_mib": max(devices, default=None), "gpu_board_before_mib": before,
        "peak_torch_allocated_mib": torch.cuda.max_memory_allocated() / 2**20 if torch else None,
        "peak_torch_reserved_mib": torch.cuda.max_memory_reserved() / 2**20 if torch else None,
        "exceptions": dict(failures),
    }
    dump(output / f"{engine}.json", {"stats": stats, "predictions": predictions})
    print(engine, len(crops), stats, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("/output"))
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_cli = commands.add_parser("prepare")
    prepare_cli.add_argument("--baseline", type=Path, default=Path("/baseline"))
    run_cli = commands.add_parser("run")
    run_cli.add_argument("engine", choices=ENGINES)
    run_cli.add_argument("--models", type=Path, default=Path("/models"))
    commands.add_parser("report")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.baseline, args.output)
    elif args.command == "run":
        run(args.output, args.engine, args.models)
    else:
        from training.scripts.pretrained_ocr_report import report

        report(args.output)


if __name__ == "__main__":
    main()
