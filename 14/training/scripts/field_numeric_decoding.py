"""Offline constrained Kansallisarkisto beam search on saved YOLO crops."""

import argparse
from pathlib import Path
import re
from time import perf_counter

from app.ml.normalization import NormalizationEngine
from training.scripts.pretrained_ocr_comparison import dump, read


NUMERIC_PREFIX = {
    "odometer_start": re.compile(r"[0-9]{0,18}"),
    "odometer_end": re.compile(r"[0-9]{0,18}"),
    "distance_km": re.compile(r"[0-9]{0,18}|[0-9]{1,14}[.,][0-9]{0,4}"),
    "working_hours": re.compile(r"[0-9]{0,8}|[0-9]{1,8}:[0-5]?[0-9]?"),
}


def numeric_token_ids(tokenizer):
    # Byte-level RoBERTa represents ASCII digits and these separators literally.
    symbols = re.compile(r"[0-9.,:]+")
    return {token_id: token for token, token_id in tokenizer.get_vocab().items() if symbols.fullmatch(token)}


def constraint(tokenizer, field, tokens):
    def allowed(_, ids):
        prefix = tokenizer.decode(ids.tolist(), skip_special_tokens=True, clean_up_tokenization_spaces=False)
        candidates = [i for i, suffix in tokens.items() if NUMERIC_PREFIX[field].fullmatch(prefix + suffix)]
        if NormalizationEngine.parse_text(field, prefix, []).value is not None:
            candidates.append(tokenizer.eos_token_id)
        return candidates or [tokenizer.eos_token_id]

    return allowed


def run(inputs, bundle, output):
    import torch
    from PIL import Image
    from app.ml.htr import HTR
    from training.scripts.htr_research import verify_bundle

    samples = [s for s in read(inputs / "inputs.json") if s["view"] == "yolo_h3" and s["class_name"] in NUMERIC_PREFIX]
    if {s["split"] for s in samples} != {"train", "val"}:
        raise ValueError("Expected only Train and Validation")
    verify_bundle(bundle)
    torch.set_num_threads(2)
    recognizer = HTR(bundle)
    recognizer.move("cuda", torch.float16)
    tokenizer = recognizer.tokenizer
    tokens = numeric_token_ids(tokenizer)
    if set("0123456789.,:") - set(tokens.values()):
        raise ValueError("Numeric tokenizer alphabet is incomplete")
    started = perf_counter()
    predictions = {}
    for index, sample in enumerate(samples, 1):
        with Image.open(inputs / sample["file"]) as image:
            pixels = recognizer.processor(images=image.convert("RGB"), return_tensors="pt").pixel_values
        pixels = pixels.to("cuda", dtype=torch.float16)
        field = sample["class_name"]
        with torch.inference_mode():
            generated = recognizer.model.generate(
                pixels, num_beams=3, num_return_sequences=3, max_new_tokens=22,
                prefix_allowed_tokens_fn=constraint(tokenizer, field, tokens), renormalize_logits=True,
                early_stopping=True,
            )
        texts = tokenizer.batch_decode(generated.detach().cpu(), skip_special_tokens=True,
                                        clean_up_tokenization_spaces=False)
        predictions[sample["id"]] = list(dict.fromkeys(texts))
        if index % 40 == 0:
            print(f"Numeric crops {index}/{len(samples)}", flush=True)
    dump(output / "numeric-hypotheses.json", {"predictions": predictions, "seconds": perf_counter() - started,
                                            "samples": len(samples), "token_count": len(tokens)})
    print(f"Numeric decoder completed {len(samples)} crops", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--inputs", type=Path, default=Path("/pretrained"))
    cli.add_argument("--bundle", type=Path, default=Path("/models/text-recognition/waybill-htr-v1"))
    cli.add_argument("--output", type=Path, default=Path("/output"))
    args = cli.parse_args()
    run(args.inputs, args.bundle, args.output)
