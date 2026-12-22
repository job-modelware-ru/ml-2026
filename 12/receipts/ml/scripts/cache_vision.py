"""Cache local Apple Vision output with IDs from a prepared split."""
import argparse
import json
import subprocess
from pathlib import Path

from receipt_common import ML, RAW


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=['train', 'validation', 'test'])
    args = parser.parse_args()
    source = ML / 'data/processed/receipt-ocr-ru-quantity-price' / (args.split + '.jsonl')
    dest = ML / 'reports' / f'vision_{args.split}.jsonl'
    data = list(map(json.loads, source.read_text().splitlines()))
    temp = dest.with_suffix('.partial')
    with temp.open('w') as stream:
        for start in range(0, len(data), 32):
            batch = data[start:start+32]
            paths = [RAW / sample['image'] for sample in batch]
            output = subprocess.check_output([ML / 'models/receipts-vision', *paths])
            for sample, line in zip(batch, output.splitlines(), strict=True):
                row = json.loads(line)
                if row['image_id'] != Path(sample['image']).stem:
                    raise ValueError('OCR output order mismatch')
                row['image_id'] = sample['image_id']
                print(json.dumps(row, ensure_ascii=False), file=stream)
            stream.flush()
    temp.replace(dest)


if __name__ == '__main__':
    main()
