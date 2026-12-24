import argparse
from contextlib import redirect_stdout
import json
import logging
import os
from pathlib import Path
import signal
import sys
from threading import Event

from app.worker import configured_model_path

logger = logging.getLogger(__name__)
pid_file = Path("/tmp/waybill-worker.pid")


def serve():
    stop = Event()

    def request_shutdown(_signal, _frame):
        stop.set()

    signal.signal(signal.SIGTERM, request_shutdown)
    signal.signal(signal.SIGINT, request_shutdown)

    queue_enabled = os.environ.get("WAYBILL_QUEUE_ENABLED") == "1"
    if not queue_enabled:
        if not configured_model_path().is_file():
            logger.info("Model is not ready for inference. Weights are missing.")
        else:
            logger.info("A checkpoint is present. Inference is unavailable at stage 2.")
    pid_file.write_text(str(os.getpid()), encoding="ascii")
    try:
        logger.info("Worker infrastructure is ready.")
        if queue_enabled:
            from app.worker.queue_service import consume

            consume(stop)
        else:
            stop.wait()
    finally:
        pid_file.unlink(missing_ok=True)
        logger.info("Worker stopped.")


def health():
    try:
        pid = int(pid_file.read_text(encoding="ascii"))
        if pid <= 1:
            return 1
        os.kill(pid, 0)
    except (OSError, ValueError):
        return 1
    return 0


def main():
    parser = argparse.ArgumentParser(description="Waybill ML worker")
    parser.add_argument("command", choices=("serve", "health", "diagnose", "classify-pdf", "detect-pdf", "recognize-pdf",
                                            "validate-pdf", "validate-recognition"),
                        nargs="?", default="serve")
    parser.add_argument("--pdf", type=Path)
    parser.add_argument("--page-model-dir", type=Path)
    parser.add_argument("--field-model-dir", type=Path)
    parser.add_argument("--htr-model-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--recognition-json", type=Path)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--validation-config", type=Path)
    parser.add_argument("--validation-context", type=Path)
    parser.add_argument("--reference-date")
    parser.add_argument("--previous-validation-json", type=Path)
    parser.add_argument("--revalidation-reason")
    for arg in ("candidate-confidence", "primary-confidence", "nms-iou",
                "horizontal-padding", "vertical-padding"):
        parser.add_argument("--"+arg, type=float)
    parser.add_argument("--imgsz", type=int)
    parser.add_argument("--max-detections", type=int)
    args = parser.parse_args()
    htr_commands = ("recognize-pdf", "validate-pdf")
    field_commands = ("detect-pdf", *htr_commands)
    pdf_commands = ("classify-pdf", *field_commands)
    detect_config = ("candidate_confidence", "primary_confidence", "nms_iou", "imgsz", "max_detections")
    crop_config = ("horizontal_padding", "vertical_padding")
    if args.command in pdf_commands and args.pdf is None:
        parser.error(f"{args.command} requires --pdf")
    if args.command not in pdf_commands and (args.pdf is not None or args.page_model_dir is not None):
        parser.error("--pdf and --page-model-dir require a PDF command")
    if args.command not in field_commands and any(getattr(args, field) is not None for field in (
            "field_model_dir", "output_dir", *detect_config, *crop_config)):
        parser.error("Field detection options require a field PDF command")
    if args.command not in htr_commands and args.htr_model_dir is not None:
        parser.error("--htr-model-dir requires a recognition PDF command")
    if args.command != "validate-recognition" and any(
        (args.recognition_json, args.output_json, args.previous_validation_json, args.revalidation_reason)
    ):
        parser.error("Replay options require validate-recognition")
    validation_commands = ("validate-pdf", "validate-recognition")
    if args.command not in validation_commands and any((args.validation_config, args.validation_context, args.reference_date)):
        parser.error("Validation options require a validation command")
    if args.command == "validate-recognition" and not (args.recognition_json and args.output_json):
        parser.error("validate-recognition requires --recognition-json and --output-json")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.command == "health":
        return health()
    if args.command == "diagnose":
        from app.worker.diagnostics import diagnose

        return diagnose()
    if args.command == "classify-pdf":
        from app.ml.exceptions import PreparationError
        from app.worker.pages import classify_pdf, configured_page_model_path

        try:
            result = classify_pdf(args.pdf, args.page_model_dir or configured_page_model_path())
        except PreparationError as exc:
            print(json.dumps({"error": exc.code}))
            return 1
        print(json.dumps(result))
        return 0
    validation_run = None
    if args.command in validation_commands:
        from datetime import date
        from functools import partial

        import yaml

        from app.ml.validation import DEFAULT, load_config
        from app.worker.validation import build_validated, encode

        try:
            config = load_config(args.validation_config or DEFAULT)
            reference = date.fromisoformat(args.reference_date) if args.reference_date else None
            contexts = json.loads(args.validation_context.read_bytes()) if args.validation_context else None
            previous = json.loads(args.previous_validation_json.read_bytes()) if args.previous_validation_json else None
            validation_run = partial(build_validated, config=config, reference_date=reference, contexts=contexts,
                                     previous=previous, reason=args.revalidation_reason)
            if args.command == "validate-recognition":
                result = validation_run(json.loads(args.recognition_json.read_bytes()))
                with args.output_json.open("x", encoding="utf-8") as file:
                    file.write(encode(result))
                print(json.dumps(result, allow_nan=False))
                return 0
        except (ValueError, KeyError, TypeError, OSError, AttributeError, yaml.YAMLError):
            print(json.dumps({"error": "invalid_validation_input_configuration_or_output"}))
            return 1
    if args.command in field_commands:
        from app.ml.exceptions import PreparationError
        from app.ml.field_cropper import FieldCropper
        from app.ml.field_detector import DetectionConfig
        from app.worker.detection import configured_field_model_path, detect_pdf
        from app.worker.pages import configured_page_model_path

        if args.output_dir is None:
            parser.error(f"{args.command} requires --output-dir")

        def overrides(keys):
            return {key: getattr(args, key) for key in keys if getattr(args, key) is not None}

        try:
            htr_directory = None
            if args.command in htr_commands:
                htr_directory = args.htr_model_dir or Path(os.environ.get(
                    "WAYBILL_HTR_MODEL_DIR", "/srv/waybill/models/text-recognition/waybill-htr-v1"))
            with redirect_stdout(sys.stderr):
                result = detect_pdf(args.pdf, args.page_model_dir or configured_page_model_path(),
                                    args.field_model_dir or configured_field_model_path(), args.output_dir,
                                    DetectionConfig(**overrides(detect_config)), FieldCropper(**overrides(crop_config)),
                                    htr_directory=htr_directory, validation_run=validation_run)
        except PreparationError as exc:
            print(json.dumps({"error": exc.code}))
            return 1
        except (ValueError, OSError, KeyError, TypeError):
            print(json.dumps({"error": "invalid_configuration_or_output"}))
            return 1
        print(json.dumps(result, allow_nan=False))
        return 0

    serve()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
