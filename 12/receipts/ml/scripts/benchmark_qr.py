"""Evaluate the QR selection step on the frozen local benchmark."""
import argparse
import json
import subprocess
from receipt_common import ML, RAW, read_jsonl, write_json
from receipt_predictor import ReceiptPredictor
from ocr_learned import score_items
from reconcile import balanced


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=['validation', 'test'])
    args = parser.parse_args()
    samples = read_jsonl(ML / 'data/processed/receipt-ocr-ru-quantity-price' / f'{args.split}.jsonl')
    baseline = read_jsonl(ML / 'reports' / f'local_{args.split}.jsonl')
    if [r['image_id'] for r in baseline] != [r['image_id'] for r in samples]:
        raise ValueError('Incomplete or mismatched predictions')
    paths = [RAW / sample['image'] for sample in samples]
    totals = subprocess.check_output([ML / 'models/receipt-total', *paths], text=True).splitlines()
    output = ML / 'reports' / f'local_qr_{args.split}.jsonl'
    model = None
    results = []
    reruns = 0
    with output.with_suffix('.partial').open('w') as stream:
        for row, path, total in zip(baseline, paths, totals, strict=True):
            prediction = {'items': row['items']}
            if total != '-':
                prediction['qr_total'] = total
                if not balanced(row['items'], total):
                    if model is None:
                        model = ReceiptPredictor()
                    candidate = model(path, qr_total=total)
                    reruns += 1
                    if candidate.get('selection') == 'qr_total':
                        prediction = candidate
                    print('QR rechecks', reruns, flush=True)
            prediction['image_id'] = row['image_id']
            results.append(prediction)
            print(json.dumps(prediction, ensure_ascii=False), file=stream, flush=True)
    output.with_suffix('.partial').replace(output)
    metrics = score_items(results, {r['image_id']: r for r in samples})
    metrics.update(split=args.split, qr_readable=sum(t != '-' for t in totals),
                   qr_rechecks=reruns, qr_selected=sum('selection' in r for r in results))
    write_json(output.with_suffix('.json'), metrics)
    print(metrics)


if __name__ == '__main__':
    main()
