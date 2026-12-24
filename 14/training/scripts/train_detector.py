import argparse
from contextlib import contextmanager
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
from threading import Event, Thread
from time import perf_counter
from unittest.mock import patch

import yaml

from training.dataset.format import sha256, write_json
from training.scripts.detector_data import CLASS_NAMES, RESOLUTIONS, audit_dataset, object_statistics, write_trainval_config


ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILES = {"e1": "e1-baseline.yaml", "e2": "e2-augmentation.yaml", "e3": "e2-augmentation.yaml"}
OFFICIAL_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt"
OFFICIAL_SHA256 = "f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36"
COMMON_DISABLED = ("flipud", "fliplr", "mosaic", "mixup", "cutmix", "copy_paste",
                   "shear", "perspective", "bgr", "multi_scale", "hsv_h", "hsv_s")
E2_AUGMENTATION = {"degrees": 1.0, "translate": 0.015, "scale": 0.04, "hsv_v": 0.10}
FULL_OPTIMIZATION = {"optimizer": "AdamW", "lr0": 0.001, "lrf": 0.01, "momentum": 0.937,
                     "weight_decay": 0.0005, "nbs": 2, "warmup_epochs": 0.0, "cos_lr": False}


def source_weights(path):
    if not path.is_file():
        raise ValueError("Official yolov8n.pt is missing")
    digest = sha256(path)
    if digest != OFFICIAL_SHA256:
        raise ValueError("Checkpoint does not match the recorded official yolov8n.pt")
    return {"source": OFFICIAL_URL, "bytes": path.stat().st_size, "sha256": digest,
            "architecture": "YOLOv8n Detection", "license": "Ultralytics AGPL-3.0 / Enterprise licensing"}


def load_config(experiment):
    if experiment not in CONFIG_FILES:
        raise ValueError("Unknown experiment")
    source = ROOT / "training/configs/experiments" / CONFIG_FILES[experiment]
    config = yaml.safe_load(source.read_text(encoding="utf-8"))
    expected = E2_AUGMENTATION if experiment in ("e2", "e3") else dict.fromkeys(E2_AUGMENTATION, 0)
    if (config["task"] != "detect" or config["mode"] != "train"
            or config["data"] != "/srv/waybill/datasets/waybill-v1/data.yaml"
            or any(config.get(name) != 0 for name in COMMON_DISABLED)
            or any(config.get(name) != value for name, value in expected.items())):
        raise ValueError("Experiment configuration differs from the approved augmentation policy")
    return config


def runtime_arguments(experiment, mode, imgsz, batch, epochs, seed):
    if mode == "full":
        resolution = 1536 if experiment == "e3" else 1280
        if (imgsz, batch, epochs, seed) != (resolution, 2, 100, 20261202):
            raise ValueError("Full mode requires the approved resolution, batch, epochs, and seed")
    elif mode not in ("smoke", "probe") or not 1 <= epochs <= 3:
        raise ValueError("This checkpoint allows at most three epochs")
    if imgsz not in RESOLUTIONS or batch not in (1, 2):
        raise ValueError("Unsupported resolution or batch size for this checkpoint")
    args = load_config(experiment)
    args.update(imgsz=imgsz, batch=batch, epochs=epochs, seed=seed, device=0, amp=True,
                workers=2, deterministic=True, cache=False, pretrained=True, val=True,
                plots=True, save=True, augmentations=[], nbs=batch, warmup_epochs=0.0)
    if mode == "probe":
        args.update(epochs=3, val=False, plots=False, save=False)
    if mode == "full":
        args.update(FULL_OPTIMIZATION, patience=20, resume=False)
    return args


def offline_ultralytics():
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["WANDB_DISABLED"] = "true"
    os.environ["COMET_MODE"] = "DISABLED"
    from ultralytics import settings

    integrations = ("sync", "clearml", "comet", "dvc", "mlflow", "raytune", "tensorboard", "wandb")
    off = {key: False for key in integrations if key in settings}
    settings.update(off)
    return off


@contextmanager
def local_plot_fonts():
    import matplotlib

    path = Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf"
    with (patch("ultralytics.data.utils.check_font", return_value=path),
          patch("ultralytics.utils.plotting.check_font", return_value=path)):
        yield


def environment():
    import torch
    import torchvision

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    names = ("torch", "torchvision", "ultralytics-opencv-headless", "opencv-python-headless", "numpy")
    device = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info(0)
    boxes = torch.tensor([[0, 0, 3, 3], [0, 0, 2, 2]], dtype=torch.float32, device="cuda:0")
    scores = torch.tensor([0.9, 0.7], device="cuda:0")
    keep = torchvision.ops.nms(boxes, scores, 0.4).tolist()
    if keep != [0]:
        raise RuntimeError("CUDA NMS produced an unexpected result")
    return {"python": platform.python_version(), "packages": {name: version(name) for name in names},
            "gpu": device.name, "gpu_total_bytes": device.total_memory, "cuda": torch.version.cuda,
            "cuda_free_before_bytes": free, "cuda_visible_total_bytes": total,
            "cuda_capability": list(torch.cuda.get_device_capability(0)), "cuda_nms": keep}


def amp_preflight(model):
    """Compare finite FP32 and FP16 predictions locally on the actual detector."""
    import torch

    device = next(model.parameters()).device
    training = model.training
    try:
        model.eval()
        pixels = torch.zeros((1, 3, 256, 256), device=device)
        with torch.no_grad():
            fp32 = model(pixels)[0].float()
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                fp16 = model(pixels)[0].float()
        return (fp32.shape == fp16.shape and bool(torch.isfinite(fp16).all())
                and bool(torch.isfinite(fp32).all()) and torch.allclose(fp32, fp16, rtol=0.05, atol=0.5))
    finally:
        model.train(training)


class DeviceSampler:
    def __init__(self):
        self.samples = []
        self.stop = Event()
        self.thread = Thread(target=self._sample, daemon=True)

    def _sample(self):
        while not self.stop.is_set():
            try:
                output = subprocess.check_output(
                    ["nvidia-smi", "-i", "0", "--query-gpu=memory.used,memory.free,utilization.gpu,temperature.gpu",
                     "--format=csv,noheader,nounits"], encoding="ascii", timeout=3)
                self.samples.append([int(value.strip()) for value in output.strip().split(",")])
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
            self.stop.wait(0.2)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_args):
        self.stop.set()
        self.thread.join()

    def peak(self):
        return {"samples": len(self.samples),
                "peak_used_mib": max((row[0] for row in self.samples), default=None),
                "min_free_mib": min((row[1] for row in self.samples), default=None),
                "peak_utilization_pct": max((row[2] for row in self.samples), default=None),
                "peak_temperature_c": max((row[3] for row in self.samples), default=None)}


class ProbeFinished(Exception):
    pass


def verify_e3_probe(path, weights, dataset):
    if path is None:
        raise ValueError("Full E3 requires a completed 1536 probe")
    sample = json.loads(path.read_bytes())
    if (sample["status"] != "probe_completed" or sample["experiment"] != "e3"
            or sample["imgsz"] != 1536 or sample["batch"] != 2 or not sample["amp_active"]
            or sample["finite_losses"] != 8 or not sample["parameters_changed"]
            or not sample["optimizer_updates"] or sample["nvidia_smi"]["min_free_mib"] is None
            or sample["nvidia_smi"]["min_free_mib"] < 1024
            or sample["weights"]["sha256"] != weights["sha256"] or sample["dataset"] != dataset):
        raise ValueError("1536 probe failed the E3 gate")


def describe_transforms(transform):
    name = type(transform).__name__
    params = {}
    for key in ("p", "degrees", "translate", "scale", "shear", "perspective", "hgain", "sgain", "vgain",
                "direction", "new_shape", "scaleup", "bgr"):
        if hasattr(transform, key):
            params[key] = getattr(transform, key)
    if name == "Albumentations":
        params["active"] = bool(transform.transform)
    if name == "Compose":
        params["children"] = [describe_transforms(item) for item in transform.transforms]
    return {"name": name, **params}


def train(args):
    import torch
    from ultralytics import YOLO
    from ultralytics.cfg import get_cfg

    weights = source_weights(args.weights)
    runtime = runtime_arguments(args.experiment, args.mode, args.imgsz, args.batch, args.epochs, args.seed)
    get_cfg(overrides=runtime)
    integrations = offline_ultralytics()
    dataset, audit = audit_dataset(args.dataset, inspect_test=args.mode == "smoke")
    if args.experiment == "e3" and args.mode == "full":
        verify_e3_probe(args.probe_report, weights, audit)
    args.output.mkdir(parents=True, exist_ok=False)
    config_path = args.output / "train-val.yaml"
    write_trainval_config(args.dataset, config_path)
    write_json(args.output / "object-statistics.json", object_statistics(dataset))
    runtime.update(model=str(args.weights.resolve()), data=str(config_path.resolve()),
                   project=str(args.output.resolve()), name="run", exist_ok=False)
    write_json(args.output / "effective-config.json", runtime)
    report = {"mode": args.mode, "experiment": args.experiment, "weights": weights,
              "dataset": audit, "environment": environment(), "integrations": integrations,
              "status": "running", "imgsz": args.imgsz, "batch": args.batch}
    write_json(args.output / "training.json", report)
    yolo = YOLO(str(args.weights.resolve()))
    if (yolo.task != "detect" or len(yolo.names) != 80
            or sum(parameter.numel() for parameter in yolo.model.parameters()) != 3_157_200):
        raise ValueError("Official checkpoint is not the expected COCO YOLOv8n detector")
    report["weights"].update(parameters=3_157_200, checkpoint_version=yolo.ckpt.get("version"),
                             checkpoint_license=yolo.ckpt.get("license"))
    source_parameter = next(yolo.model.parameters()).detach().cpu().clone()
    batch_times, epoch_times, losses, scaler_values, epoch_metrics = [], [], [], [], []
    initial = []
    batch_start = 0.0
    epoch_start = None
    parameter_updated = False
    optimizer_updates = 0
    optimizer_attempts = amp_skips = 0

    def optimizer_step(_optimizer, _args, _kwargs):
        nonlocal optimizer_updates
        optimizer_updates += 1

    def prepared(trainer):
        parameters = [p for p in trainer.model.parameters() if p.requires_grad]
        initial.extend((p, p.detach().clone()) for p in parameters)
        report["pretrained_backbone_verified"] = torch.equal(initial[0][1].cpu(), source_parameter)
        report["amp_active"] = bool(trainer.amp and trainer.scaler.is_enabled())
        if not report["pretrained_backbone_verified"] or not report["amp_active"]:
            raise RuntimeError("Expected pretrained backbone and enabled FP16 AMP")
        if [trainer.model.names[i] for i in range(len(CLASS_NAMES))] != list(CLASS_NAMES):
            raise RuntimeError("Detector class order differs from annotations")
        report["transforms"] = {
            "train": describe_transforms(trainer.train_loader.dataset.transforms),
            "val": describe_transforms(trainer.test_loader.dataset.transforms) if trainer.test_loader else None,
            "albumentations_empty": runtime["augmentations"] == [],
        }
        trainer.optimizer.register_step_post_hook(optimizer_step)
        original_step = trainer.optimizer_step

        def tracked_step():
            nonlocal optimizer_attempts, amp_skips
            optimizer_attempts += 1
            before, scale = optimizer_updates, trainer.scaler.get_scale()
            original_step()
            if optimizer_updates == before and trainer.scaler.get_scale() < scale:
                amp_skips += 1

        trainer.optimizer_step = tracked_step

    def start_batch(_trainer):
        nonlocal batch_start
        torch.cuda.synchronize()
        batch_start = perf_counter()

    def end_batch(trainer):
        nonlocal parameter_updated
        torch.cuda.synchronize()
        batch_times.append((perf_counter() - batch_start) * 1000)
        if trainer.batch_size != args.batch:
            raise RuntimeError("CUDA OOM: trainer changed the requested batch size")
        loss = float(trainer.loss.detach().cpu())
        if not torch.isfinite(trainer.loss).all() or not all(torch.isfinite(x).all() for x in trainer.loss_items.values()):
            raise RuntimeError("Non-finite training loss")
        losses.append(loss)
        scaler_values.append(float(trainer.scaler.get_scale()))
        if not parameter_updated:
            parameter_updated = any(not torch.equal(p.detach(), baseline) for p, baseline in initial)
        if args.mode == "probe" and len(batch_times) >= 8:
            raise ProbeFinished()

    def start_epoch(_trainer):
        nonlocal epoch_start
        epoch_start = perf_counter()

    def end_epoch(trainer):
        nonlocal epoch_start
        if epoch_start is not None:
            epoch_times.append(perf_counter() - epoch_start)
            epoch_start = None
            epoch_metrics.append({
                "epoch": trainer.epoch + 1, "seconds": epoch_times[-1], "batches": len(batch_times),
                "optimizer_attempts": optimizer_attempts, "optimizer_updates": optimizer_updates,
                "amp_skips": amp_skips, "gradient_accumulation": trainer.accumulate,
                "learning_rates": [float(group["lr"]) for group in trainer.optimizer.param_groups],
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            })
            write_json(args.output / "epoch-telemetry.json", epoch_metrics)

    yolo.add_callback("on_pretrain_routine_end", prepared)
    yolo.add_callback("on_train_batch_start", start_batch)
    yolo.add_callback("on_train_batch_end", end_batch)
    yolo.add_callback("on_train_epoch_start", start_epoch)
    yolo.add_callback("on_fit_epoch_end", end_epoch)
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    try:
        with (DeviceSampler() as sampler, local_plot_fonts(),
              patch("ultralytics.engine.trainer.check_amp", amp_preflight)):
            yolo.train(**runtime)
        report["status"] = "completed"
    except ProbeFinished:
        report["status"] = "probe_completed"
    except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
        report["status"] = "cuda_oom" if "out of memory" in str(exc).lower() or "cuda oom" in str(exc).lower() else "error"
        report["error"] = str(exc)
        if report["status"] == "error":
            raise
    except Exception as exc:
        report["status"] = "error"
        report["error"] = type(exc).__name__
        raise
    finally:
        if report["status"] in {"completed", "probe_completed"} and not (losses and parameter_updated and optimizer_updates):
            report["status"] = "error"
            report["error"] = "No verified optimizer update"
        report.update(
            torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            nvidia_smi=sampler.peak(),
            step_times_ms=batch_times,
            median_step_ms=median(batch_times[1:] or batch_times) if batch_times else None,
            epoch_times_seconds=epoch_times,
            elapsed_seconds=perf_counter() - start,
            finite_losses=len(losses),
            parameters_changed=parameter_updated,
            optimizer_updates=optimizer_updates,
            optimizer_attempts=optimizer_attempts,
            amp_skips=amp_skips,
            amp_scales=scaler_values,
            epochs_completed=len(epoch_times),
            stop_reason=("epoch_limit" if len(epoch_times) == runtime["epochs"] else
                         "early_stopping" if report["status"] == "completed" else report["status"]),
        )
        write_json(args.output / "training.json", report)
    if report["status"] != "cuda_oom" and (not losses or not parameter_updated or not optimizer_updates):
        raise RuntimeError("No verified optimizer update")
    return report["status"]


def main():
    parser = argparse.ArgumentParser(description="Run an approved YOLOv8n detector experiment")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--experiment", choices=CONFIG_FILES, default="e1")
    parser.add_argument("--mode", choices=("smoke", "probe", "full"), default="smoke")
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--probe-report", type=Path)
    args = parser.parse_args()
    try:
        status = train(args)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Detector setup failed: {exc}\n")
    return 3 if status == "cuda_oom" else 0


if __name__ == "__main__":
    raise SystemExit(main())
