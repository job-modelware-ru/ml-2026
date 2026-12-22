"""Benchmark upload preprocessing, QR reading and prediction without HTTP overhead."""
import argparse
import json
import resource
import sys
from statistics import median
from time import perf_counter
from receipt_common import ML, RAW, read_jsonl, write_json
from ocr_learned import score_items
sys.path.insert(0, str(ML.parent))
from backend.app import app, process_photo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=['test', 'validation'])
    split = parser.parse_args().split
    samples = read_jsonl(ML / 'data/processed/receipt-ocr-ru-quantity-price' / f'{split}.jsonl')
    cache_dir = ML / 'data/processed/adapter-ocr' / split
    cache_dir.mkdir(parents=True, exist_ok=True)
    output = ML / 'reports' / f'adapter_{split}.jsonl'
    app.state.predictor = None
    results = []
    with output.with_suffix('.partial').open('w') as stream:
        for index, sample in enumerate(samples, 1):
            data = (RAW / sample['image']).read_bytes()
            cache = {}
            start = perf_counter()
            result = process_photo(data, app, cache=cache)
            result.update(image_id=sample['image_id'], seconds=round(perf_counter()-start, 3))
            cache['image_id'] = sample['image_id']
            write_json(cache_dir / f'{index:04d}.json', cache)
            results.append(result)
            print(json.dumps(result, ensure_ascii=False), file=stream, flush=True)
            if index % 10 == 0:
                print(index, len(samples), flush=True)
    output.with_suffix('.partial').replace(output)
    metrics = score_items(results, {r['image_id']: r for r in samples})
    metrics.update(split=split, empty=sum(not r['items'] for r in results),
                   median_seconds=median(r['seconds'] for r in results),
                   cold_seconds=results[0]['seconds'],
                   peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   child_peak_rss_bytes=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    write_json(output.with_suffix('.json'), metrics)
    print(metrics)


if __name__ == '__main__':
    main()
