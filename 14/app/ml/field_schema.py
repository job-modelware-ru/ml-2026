import json
from pathlib import Path


def canonical_classes():
    schema = Path(__file__).with_name("classes.v1.json")
    classes = json.loads(schema.read_bytes())["classes"]
    if [row["id"] for row in classes] != list(range(10)):
        raise ValueError("Invalid canonical schema")
    return [row["name"] for row in classes]
