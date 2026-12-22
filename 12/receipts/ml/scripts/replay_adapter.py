"""Replay complete adapter OCR caches and check parity with image inference."""
import argparse
import json
import joblib
from receipt_common import ML, read_jsonl, write_json
from ocr_learned import MODEL, extract_items, score_items


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=['validation', 'test'])
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    split = args.split
    samples = read_jsonl(ML / 'data/processed/receipt-ocr-ru-quantity-price' / f'{split}.jsonl')
    cache_dir = ML / 'data/processed/adapter-ocr' / split
    original = read_jsonl(ML / 'reports' / f'adapter_{split}.jsonl')
    if [r['image_id'] for r in original] != [r['image_id'] for r in samples]:
        raise ValueError('Expected a complete adapter benchmark in split order')
    model = joblib.load(MODEL)
    results = []
    for index, reference in enumerate(original, 1):
        cache = json.loads((cache_dir / f'{index:04d}.json').read_text())
        if reference['image_id'] != cache['image_id']:
            raise ValueError(f'Wrong cache at row {index}')
        result = extract_items(cache['row'], cache['vision'], cache['height'], model,
                               .5, 65, cache['qr_total'])
        result['image_id'] = cache['image_id']
        if cache['qr_total']:
            result['qr_total'] = cache['qr_total']
        if args.check and result != {k: v for k, v in reference.items() if k != 'seconds'}:
            raise ValueError(f"Prediction mismatch for {cache['image_id']}")
        results.append(result)
    if args.check:
        print(f'{len(results)} predictions match image inference')
        return
    path = ML / 'reports' / f'replay_{split}.jsonl'
    path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in results))
    metrics = score_items(results, {r['image_id']: r for r in samples})
    write_json(path.with_suffix('.json'), metrics)
    print(metrics)


if __name__ == '__main__':
    main()
