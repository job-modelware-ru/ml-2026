"""Run the deployed predictor on a complete split, one image at a time on macOS."""
import argparse
import json
import resource
from statistics import median
from ocr_learned import score_items
from time import perf_counter
from receipt_common import ML, RAW, read_jsonl
from receipt_predictor import ReceiptPredictor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=['validation', 'test'])
    parser.add_argument('--summarize-only', action='store_true')
    args = parser.parse_args()
    if args.summarize_only:
        return summarize(args.split)
    samples = read_jsonl(ML / 'data/processed/receipt-ocr-ru-quantity-price' / f'{args.split}.jsonl')
    output = ML / 'reports' / f'local_{args.split}.jsonl'
    started = perf_counter()
    model = ReceiptPredictor()
    print('Startup seconds', perf_counter() - started, flush=True)
    with output.with_suffix('.partial').open('w') as stream:
        for index, sample in enumerate(samples, 1):
            start = perf_counter()
            result = model(RAW / sample['image'])
            result.update(image_id=sample['image_id'], seconds=round(perf_counter()-start, 3),
                          peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                          child_peak_rss=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
            print(json.dumps(result, ensure_ascii=False), file=stream, flush=True)
            if index % 10 == 0:
                print(index, len(samples), round(perf_counter()-started, 1), flush=True)
    output.with_suffix('.partial').replace(output)
    summarize(args.split)


def summarize(split):
    output = ML / 'reports' / f'local_{split}.jsonl'
    predictions = read_jsonl(output)
    samples = read_jsonl(ML / 'data/processed/receipt-ocr-ru-quantity-price' / f'{split}.jsonl')
    if [r['image_id'] for r in predictions] != [r['image_id'] for r in samples]:
        raise ValueError('Incomplete or mismatched benchmark')
    metrics = score_items(predictions, {r['image_id']: r for r in samples})
    metrics.update(split=split, median_seconds=median(r['seconds'] for r in predictions),
                   peak_rss_bytes=max(r['peak_rss'] for r in predictions),
                   child_peak_rss_bytes=max(r['child_peak_rss'] for r in predictions))
    output.with_suffix('.json').write_text(json.dumps(metrics, indent=2) + '\n')
    print(metrics)


if __name__ == '__main__':
    main()
