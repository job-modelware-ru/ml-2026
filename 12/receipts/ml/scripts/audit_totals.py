"""Compare decoded fiscal totals and predicted item sums without retaining QR data."""
from collections import Counter
from decimal import Decimal
from pathlib import Path
import argparse
import subprocess

from receipt_common import ML, RAW, read_jsonl, write_json


def amounts(items):
    return Counter(Decimal(str(x['sum']).replace(',', '.')) if x.get('sum') is not None else None for x in items)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('predictions', type=Path)
    parser.add_argument('--split', choices=['validation','test'], default='validation')
    args = parser.parse_args()
    samples = read_jsonl(ML / 'data/processed/receipt-ocr-ru-quantity-price' / f'{args.split}.jsonl')
    predictions = read_jsonl(args.predictions)
    lookup = {r['image_id']: r['items'] for r in predictions}
    if len(predictions) != len(samples) or set(lookup) != {s['image_id'] for s in samples}:
        raise ValueError('Predictions must cover the complete split exactly once')
    totals = subprocess.check_output([ML / 'models/receipt-total', *(RAW / s['image'] for s in samples)], text=True)
    counts = Counter()
    for sample, raw in zip(samples, totals.splitlines(), strict=True):
        if raw == '-':
            counts['unreadable'] += 1
            continue
        actual = amounts(lookup[sample['image_id']])
        expected = amounts(sample['target']['items'])
        total = Decimal(raw)
        if None in expected or sum(expected.elements()) != total:
            counts['reference_total_differs'] += 1
        matches = bool(actual) and None not in actual and sum(actual.elements()) == total
        key = 'balanced' if matches else 'incomplete_or_unbalanced'
        counts[key] += 1
        if expected != actual:
            counts[key + '_different_item_amounts'] += 1
    result = dict(split=args.split, receipts=len(samples), **counts)
    write_json(args.predictions.with_suffix('.totals.json'), result)
    print(result)


if __name__ == '__main__':
    main()
