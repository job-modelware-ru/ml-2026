"""Re-run photos affected by empty-result recovery or a catalog size conflict."""
import json
from receipt_common import ML, RAW, read_jsonl, write_json
from receipt_predictor import ReceiptPredictor
from ocr_learned import pack_sizes, score_items


def affected(row):
    return not row['items'] or any(
        x.get('name_source') == 'catalog' and pack_sizes(x['raw_name']) and pack_sizes(x['name'])
        and pack_sizes(x['raw_name']).isdisjoint(pack_sizes(x['name'])) for x in row['items']
    )


def main():
    samples = read_jsonl(ML/'data/processed/receipt-ocr-ru-quantity-price/test.jsonl')
    baseline = read_jsonl(ML/'reports/local_qr_test.jsonl')
    if [s['image_id'] for s in samples] != [r['image_id'] for r in baseline]:
        raise ValueError('Expected the full test split in order')
    model = ReceiptPredictor()
    result = []
    output = ML/'reports/recovery_test.jsonl'
    for sample, row in zip(samples, baseline, strict=True):
        if affected(row):
            prediction = model(RAW/sample['image'], qr_total=row.get('qr_total'))
            print(row['image_id'], len(prediction['items']), flush=True)
            row = dict(prediction, image_id=row['image_id'])
        result.append(row)
    output.write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in result))
    metrics = score_items(result, {r['image_id']: r for r in samples})
    metrics.update(split='test', reruns=sum(map(affected, baseline)), empty=sum(not r['items'] for r in result))
    write_json(output.with_suffix('.json'), metrics)
    print(metrics)


if __name__ == '__main__':
    main()
