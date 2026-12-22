"""Refresh only tilted images in the PP-OCRv6 validation cache."""
import json
import cv2
from deskew import orient
from receipt_common import ML, RAW
from receipt_predictor import ReceiptPredictor
from train_ocr_lines import rows


def main():
    reports = ML / 'reports'
    vision = {r['image_id']: r for r in rows(reports / 'vision_validation.jsonl')}
    model = ReceiptPredictor()
    with (reports / 'upright_paddle.jsonl').open('w') as paddle_file, \
         (reports / 'upright_vision.jsonl').open('w') as vision_file:
        for original in rows(reports / 'ppocr_v6_validation.jsonl'):
            key = original['image_id']
            image = cv2.imread(str(RAW / original['image']))
            upright, secondary, angle = orient(image, vision[key])
            if angle:
                print(key, round(angle, 1), flush=True)
                primary = model.read_boxes(upright)
            else:
                primary = {k: v for k, v in original.items() if k.startswith('rec_')}
            print(json.dumps(dict(primary, image_id=key)), file=paddle_file)
            print(json.dumps(secondary), file=vision_file)


if __name__ == '__main__':
    main()
