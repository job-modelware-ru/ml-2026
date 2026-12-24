import argparse
import json
from pathlib import Path
import sys

import yaml

from app.ml.dataset import prepare_dataset
from app.ml.exceptions import PreparationError
from app.ml.preparation_config import load_config


def main():
    parser = argparse.ArgumentParser(description="Prepare PDF page images for Waybill Analyzer")
    parser.add_argument("--input", type=Path, default=Path("/data/raw"))
    parser.add_argument("--output", type=Path, default=Path("/data/processed"))
    parser.add_argument("--dpi", type=int)
    parser.add_argument("--config", type=Path, default=Path("training/configs/preprocessing.yaml"))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        config = load_config(args.config, args.dpi)
    except (OSError, ValueError, TypeError, yaml.YAMLError):
        print(json.dumps({"error": "invalid_config"}), file=sys.stderr)
        return 2
    try:
        report = prepare_dataset(args.input, args.output, config,
                                 dry_run=args.dry_run, overwrite=args.overwrite)
    except (PreparationError, OSError) as exc:
        print(json.dumps({"error": getattr(exc, "code", "io_error")}), file=sys.stderr)
        return 2
    # Keep console output aggregate-only. Document hashes remain in the local report.
    print(json.dumps({key: value for key, value in report.items() if key != "documents"}, indent=2))
    return int(bool(report["errors"]))


if __name__ == "__main__":
    raise SystemExit(main())
