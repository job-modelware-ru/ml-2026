import argparse
import json
import os
from pathlib import Path
import sys

from training.annotation.validation import issue_summary, validate_tasks, write_export
from training.annotation.workflow import (
    PROJECT_TITLE, Studio, WorkflowError, atomic_write, import_pages, label_config, load_schema,
)


def private_output(path: Path, work: Path) -> Path:
    target, root = path.resolve(), work.resolve()
    if not target.is_relative_to(root) or target == root:
        raise WorkflowError("Output must be inside the local annotation workspace")
    if target.relative_to(root).parts[0] in ("originals", "synthetic"):
        raise WorkflowError("Output may not be placed in a served media directory")
    return target


def main():
    parser = argparse.ArgumentParser(description="Local Waybill Label Studio workflow")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("import")
    config = commands.add_parser("label-config")
    config.add_argument("--output", type=Path)
    export = commands.add_parser("export")
    export.add_argument("--output", type=Path, required=True)
    validate = commands.add_parser("validate")
    validate.add_argument("--input", type=Path, required=True)
    validate.add_argument("--report", type=Path)
    validate.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()
    work = Path("/work")
    try:
        schema = load_schema()
        if args.command == "label-config":
            xml = label_config(schema)
            if args.output is None:
                print(xml)
            else:
                output = private_output(args.output, work)
                if output.exists() and output.read_text(encoding="utf-8") != xml + "\n":
                    raise WorkflowError("Label config output already exists")
                if not output.exists():
                    atomic_write(output, (xml + "\n").encode())
            return 0
        if args.command == "validate":
            tasks = json.loads(args.input.read_bytes())
            folder = "synthetic" if args.synthetic else "originals"
            _, issues = validate_tasks(tasks, schema, work / folder, media_folder=folder)
            summary = {"tasks": len(tasks), **issue_summary(issues)}
            if args.report is not None:
                output = private_output(args.report, work)
                if output.exists():
                    raise WorkflowError("Validation report output already exists")
                output.parent.mkdir(parents=True, exist_ok=True)
                atomic_write(output, json.dumps({"summary": summary, "issues": issues}, indent=2).encode())
        else:
            api = Studio(os.environ.get("LABEL_STUDIO_USER_TOKEN"))
            if args.command == "import":
                summary = import_pages(api, Path("/input"), work, schema)
            else:
                output = private_output(args.output, work)
                project = api.project(PROJECT_TITLE, schema)
                raw = api.export_json(project["id"])
                summary = write_export(output, raw, json.loads(raw), schema, work / "originals")
        print(json.dumps(summary, ensure_ascii=False))
        return int(bool(summary.get("errors", 0)))
    except WorkflowError as error:
        print(str(error), file=sys.stderr)
        return 2
    except (OSError, ValueError, TypeError, KeyError):
        print("Invalid input or local file access error", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
