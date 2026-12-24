import logging
import os
from pathlib import Path
from threading import Event, Thread
from time import perf_counter

from sqlalchemy.exc import SQLAlchemyError

from app.config.database import database_engine
from app.db.queue import LeaseLost, advisory, claim, fail, heartbeat
from app.db.results import complete, ingest_context, inventory
from app.ml.exceptions import PreparationError
from app.ml.field_detector import DetectionConfig
from app.ml.validation import load_config
from app.storage import checked_file, reserve_space, safe_path, limits
from app.worker.detection import configured_field_model_path, detect_pdf, load_models
from app.worker.pages import configured_page_model_path
from app.worker.validation import build_validated


log = logging.getLogger(__name__)


class JobFailure(RuntimeError):
    def __init__(self, code, retryable=False):
        self.code = code
        self.retryable = retryable


class Pipeline:
    def __init__(self):
        self.models = None
        self.config = DetectionConfig()
        self.validation = load_config()
        self.page = configured_page_model_path()
        self.field = configured_field_model_path()
        self.htr = Path(os.environ.get("WAYBILL_HTR_MODEL_DIR", "/srv/waybill/models/text-recognition/waybill-htr-v1"))

    def run(self, source, token):
        import torch

        if not torch.cuda.is_available():
            raise JobFailure("cuda_unavailable", retryable=True)
        settings = limits()
        path = checked_file(source["storage_key"], source["sha256"])
        reserve_space(path.parent, source["page_count"] * settings.max_page_pixels * 6)
        started = perf_counter()
        cold = self.models is None
        if cold:
            models = load_models(self.page, self.field, self.htr, self.config)
            for name, result in zip(("field", "text", "page"), (models[0].status, models[1].status, models[3])):
                if result != "ready":
                    raise JobFailure(f"{name}_{result}", retryable=result == "cuda_oom")
            self.models = models
        prefix = f"runs/{source['id']}/{token}"
        report = detect_pdf(path, self.page, self.field, safe_path(prefix), self.config,
                            htr_directory=self.htr, models=self.models, limits=settings, keep_page_images=True)
        if any(page["detector_status"] == "cuda_oom" for page in report["pages"]):
            raise JobFailure("detector_cuda_oom", retryable=True)
        if not any(page["detector_status"] == "ready" for page in report["pages"]):
            raise JobFailure("no_processed_pages")
        report["worker_metrics"] = {"cold": cold, "elapsed_ms": (perf_counter()-started)*1000}
        return prefix, report


def keep_alive(engine, stopped, job_id, token):
    while not stopped.wait(10):
        try:
            with engine.begin() as db:
                if not heartbeat(db, job_id, token):
                    return
        except SQLAlchemyError:
            log.warning("job heartbeat unavailable")


def process(engine, pipeline, claimed):
    import torch

    job_id, token, attempt, source = claimed
    done = Event()
    pulse = Thread(target=keep_alive, args=(engine, done, job_id, token), daemon=True)
    pulse.start()
    try:
        prefix, report = pipeline.run(source, token)
        with engine.connect() as db:
            historical = ingest_context(db, source["id"], report["source_document_id"])
        contexts = {g["waybill_id"]: historical for g in report["groups"]} if historical else None
        validated = build_validated(report, pipeline.validation, contexts=contexts)
        records = inventory(prefix, report, validated)
        with engine.begin() as db:
            complete(db, job_id, token, source, report, validated, records, historical)
        log.info("processing attempt completed")
        return
    except LeaseLost:
        return
    except JobFailure as exc:
        code, retry = exc.code, exc.retryable
    except PreparationError as exc:
        code, retry = exc.code, False
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        code, retry = "cuda_oom", True
    except SQLAlchemyError:
        code, retry = "database_unavailable", True
    except FileNotFoundError:
        code, retry = "artifact_missing", False
    except OSError:
        code, retry = "storage_error", True
    except Exception:
        code, retry = "processing_error", False
    finally:
        done.set()
        pulse.join()
    try:
        with engine.begin() as db:
            fail(db, job_id, token, attempt, code, retry)
    except (SQLAlchemyError, LeaseLost):
        log.warning("attempt disposition unavailable; lease will be recovered")
    log.warning("processing attempt unsuccessful: %s", code)


def consume(stop):
    engine, pipeline = database_engine(), Pipeline()
    log.info("PostgreSQL worker is polling")
    while not stop.is_set():
        try:
            with engine.connect() as lock:
                try:
                    with lock.begin():
                        claimed = claim(lock)
                    if claimed:
                        try:
                            process(engine, pipeline, claimed)
                        finally:
                            advisory(lock, claimed[0], release=True)
                except BaseException:
                    lock.invalidate()
                    raise
        except SQLAlchemyError:
            log.warning("queue database unavailable")
        stop.wait(1)
