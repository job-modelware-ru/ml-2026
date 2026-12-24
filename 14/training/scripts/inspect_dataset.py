import argparse
import json
from pathlib import Path
import sys

import yaml

from app.ml.dataset import atomic_write
from app.ml.dataset_inspection import inspect_processed, inspect_sources
from app.ml.exceptions import PreparationError
from app.ml.preparation_config import load_config


def main():
    parser = argparse.ArgumentParser(description="Inspect local PDF and processed datasets without names")
    parser.add_argument("--input", type=Path, default=Path("/data/raw"))
    parser.add_argument("--processed", type=Path, default=Path("/data/processed"))
    parser.add_argument("--config", type=Path, default=Path("training/configs/preprocessing.yaml"))
    parser.add_argument("--dpi", type=int)
    parser.add_argument("--json", type=Path, help="optionally save the same JSON to a local file")
    args = parser.parse_args()
    try:
        config = load_config(args.config, args.dpi)
    except (OSError, ValueError, TypeError, yaml.YAMLError):
        print(json.dumps({"error": "invalid_config"}), file=sys.stderr)
        return 2
    try:
        report = {
            "sources": inspect_sources(args.input, config.pdf),
            "processed": inspect_processed(args.processed),
        }
        payload = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
        if args.json:
            destination = args.json.resolve()
            if destination.is_relative_to(args.input.resolve()):
                raise PreparationError("output_inside_input")
            if destination.exists():
                raise PreparationError("inspection_output_exists")
            atomic_write(destination, (payload + "\n").encode())
    except (PreparationError, OSError) as exc:
        print(json.dumps({"error": getattr(exc, "code", "io_error")}), file=sys.stderr)
        return 2
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
