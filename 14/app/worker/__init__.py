
import os
from pathlib import Path


def configured_model_path():
    return Path(os.environ.get("WAYBILL_MODEL_FILE", "/srv/waybill/models/waybill.pt"))
