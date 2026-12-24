import json
from time import perf_counter

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps


SIZE = (1022, 182)


def valid_rgb(rgb):
    return (isinstance(rgb, np.ndarray) and rgb.dtype == np.uint8 and rgb.ndim == 3 and
            rgb.shape[2] == 3 and rgb.size > 0)


def prepare(rgb, mode):
    if not valid_rgb(rgb):
        raise ValueError("Invalid HTR RGB crop")
    image = Image.fromarray(rgb)
    if mode == "H0":
        return image
    if mode == "H1":
        return ImageOps.pad(image, SIZE, method=Image.Resampling.BICUBIC, color=(255, 255, 255))
    if mode == "H2":
        return ImageOps.grayscale(image).convert("RGB")
    if mode == "H3":
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        gray[:, :, 0] = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8)).apply(gray[:, :, 0])
        return Image.fromarray(cv2.cvtColor(gray, cv2.COLOR_LAB2RGB))
    raise ValueError("Unknown HTR preprocessing")


class HTR:
    def __init__(self, directory):
        from transformers import BitImageProcessor, RobertaTokenizer, VisionEncoderDecoderModel

        config = json.loads((directory / "processor_config.json").read_bytes())["image_processor"]
        if config["size"] != {"height": SIZE[1], "width": SIZE[0]} or config["do_center_crop"]:
            raise ValueError("Unexpected HTR processor geometry")
        # Equivalent to the publisher's container class using local built-ins.
        self.processor = BitImageProcessor.from_dict(config)
        self.tokenizer = RobertaTokenizer.from_pretrained(directory, local_files_only=True)
        self.directory = directory
        self.model = VisionEncoderDecoderModel.from_pretrained(
            directory, local_files_only=True, use_safetensors=True, attn_implementation="sdpa"
        ).eval()
        self.generation = self.model.generation_config.to_dict()

    def move(self, device, dtype):
        self.device = torch.device(device)
        self.dtype = dtype
        self.model.to(device=self.device, dtype=dtype)

    def recognize(self, rgb, mode, beams=1, check_scores=False):
        started = perf_counter()
        text = ""
        length = None
        reached_limit = False
        try:
            image = prepare(rgb, mode)
            processed = self.processor(images=image, return_tensors="pt").pixel_values
            if tuple(processed.shape) != (1, 3, SIZE[1], SIZE[0]) or not torch.isfinite(processed).all():
                raise ValueError("Nonfinite or unexpected processor output")
            pixels = processed.to(self.device, dtype=self.dtype)
            with torch.inference_mode():
                # The published default is greedy. The optional contrast uses three beams.
                generated = self.model.generate(pixel_values=pixels, num_beams=beams,
                                                return_dict_in_generate=check_scores, output_scores=check_scores)
            tokens = generated.sequences if check_scores else generated
            if check_scores and not all(torch.isfinite(scores).all() for scores in generated.scores):
                raise RuntimeError("Nonfinite generation scores")
            ids = tokens[0].detach().cpu().tolist()
            text = self.tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            length = len(ids)
            reached_limit = length >= self.generation["max_length"]
            status = "ok" if text else "empty"
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            status = "cuda_oom"
        except (ValueError, TypeError):
            status = "invalid_image"
        except RuntimeError:
            status = "inference_error"
        return {"text": text, "status": status, "time_ms": (perf_counter()-started)*1000,
                "confidence": None, "score_type": None, "token_count": length, "limit_reached": reached_limit}
