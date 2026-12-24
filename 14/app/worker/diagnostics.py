from importlib import import_module, metadata
import json
import platform
import tempfile

from app.worker import configured_model_path


def diagnose():
    weights_present = configured_model_path().is_file()
    report = {
        "python": platform.python_version(),
        "packages": {},
        "model": {
            "weights_present": weights_present,
            "inference_ready": False,
            "status": "inference_pending" if weights_present else "weights_missing",
        },
    }
    imported = {}
    errors = []

    for module, distribution in (
        ("torch", "torch"),
        ("torchvision", "torchvision"),
        ("ultralytics", "ultralytics-opencv-headless"),
        ("easyocr", "easyocr"),
        ("cv2", "opencv-python-headless"),
        ("pymupdf", "PyMuPDF"),
        ("numpy", "numpy"),
    ):
        try:
            imported[module] = import_module(module)
            report["packages"][distribution] = metadata.version(distribution)
        except Exception as exc:
            errors.append(f"{module} import failed ({type(exc).__name__})")

    opencv_distributions = {
        "opencv-python",
        "opencv-python-headless",
        "opencv-contrib-python",
        "opencv-contrib-python-headless",
    }
    installed_opencv = []
    for distribution in sorted(opencv_distributions):
        installed_opencv.extend(distribution for _ in metadata.distributions(name=distribution))
    report["opencv_distributions"] = installed_opencv
    if installed_opencv != ["opencv-python-headless"]:
        errors.append("Expected only the opencv-python-headless distribution")

    if "torch" in imported:
        torch = imported["torch"]
        report["cuda_runtime"] = torch.version.cuda
        report["cuda_available"] = torch.cuda.is_available()
        if not report["cuda_available"]:
            errors.append("CUDA is unavailable")
        else:
            try:
                gpu = torch.cuda.get_device_properties(0)
                free_bytes, _ = torch.cuda.mem_get_info(0)
                report["gpu"] = {
                    "name": gpu.name,
                    "vram_bytes": gpu.total_memory,
                    "free_before_checks_bytes": free_bytes,
                }
                torch.cuda.reset_peak_memory_stats(0)
                tensor = torch.ones((16, 16), device="cuda")
                result = (tensor @ tensor)[0, 0].item()
                if result != 16.0:
                    raise RuntimeError("Unexpected CUDA matrix result")
                report["cuda_matmul"] = result
                if "torchvision" in imported:
                    keep = imported["torchvision"].ops.nms(
                        torch.tensor([[0.0, 0.0, 1.0, 1.0]], device="cuda"),
                        torch.tensor([1.0], device="cuda"),
                        0.5,
                    )
                    report["cuda_nms"] = keep.tolist()
                    if report["cuda_nms"] != [0]:
                        raise RuntimeError("Unexpected CUDA NMS result")
                if "ultralytics" in imported:
                    model = imported["ultralytics"].YOLO("yolov8n.yaml").model.to("cuda").eval()
                    with torch.inference_mode():
                        output = model(torch.zeros((1, 3, 64, 64), device="cuda"))
                    report["yolov8n_architecture_forward_device"] = str(output[0].device)
                    if output[0].device.type != "cuda":
                        raise RuntimeError("YOLOv8n forward did not use CUDA")
                torch.cuda.synchronize(0)
                report["gpu"]["pytorch_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(0)
                report["gpu"]["pytorch_peak_reserved_bytes"] = torch.cuda.max_memory_reserved(0)
            except Exception as exc:
                errors.append(f"CUDA checks failed ({type(exc).__name__})")

    if {"pymupdf", "numpy", "cv2"} <= imported.keys():
        try:
            pymupdf, np, cv2 = (imported[name] for name in ("pymupdf", "numpy", "cv2"))
            with tempfile.TemporaryFile() as pdf, pymupdf.open() as document:
                document.new_page(width=64, height=64)
                pdf.write(document.tobytes())
                pdf.seek(0)
                with pymupdf.open(stream=pdf.read(), filetype="pdf") as reopened:
                    pixmap = reopened[0].get_pixmap()
                    rgb = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape((64, 64, 3))
                    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            report["pdf_render_and_opencv"] = list(gray.shape)
        except Exception as exc:
            errors.append(f"PDF/OpenCV checks failed ({type(exc).__name__})")

    report["errors"] = errors
    print(json.dumps(report, indent=2))
    return int(bool(errors))
