"""Reusable local receipt predictor: PP-OCR detection, Cyrillic OCR, item classifier."""
import os, json, logging, subprocess
from pathlib import Path
import joblib
import cv2
from deskew import orient
from ocr_learned import extract_items
from rerecognize_v6 import load_recognizer, rerecognize
ML=Path(__file__).resolve().parents[1]

class ReceiptPredictor:
    def __init__(self, threshold=0.5, catalog_threshold=65):
        os.environ.setdefault('PADDLE_PDX_CACHE_HOME',str(ML/'models/paddleocr-cache'))
        os.environ.setdefault('PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK','True')
        from paddleocr import TextDetection
        self.detector=TextDetection(model_name='PP-OCRv5_mobile_det',limit_side_len=736,limit_type='min',device='cpu',cpu_threads=4,enable_mkldnn=False)
        self.recognizer=load_recognizer()
        self.bundle=joblib.load(ML/'models/ocr-lines.joblib')
        self.threshold=threshold
        self.catalog_threshold=catalog_threshold

    def __call__(self,image_path,qr_total=None, *, cache=None):
        path=Path(image_path)
        image=cv2.imread(str(path))
        if image is None: raise ValueError(f'Cannot read image: {path}')
        vision = ML / 'models/receipts-vision'
        secondary = None
        if vision.is_file():
            try:
                data = subprocess.check_output([str(vision), str(path.resolve())], timeout=15)
                image, secondary, _ = orient(image, json.loads(data))
            except (OSError, subprocess.SubprocessError, ValueError):
                logging.exception("Vision OCR unavailable")
        row = self.read_boxes(image)
        if cache is not None:
            cache.update(row=row, vision=secondary, height=image.shape[0], qr_total=qr_total)
        result = extract_items(row, secondary, image.shape[0], self.bundle, self.threshold,
                               self.catalog_threshold, qr_total)
        if qr_total:
            result['qr_total'] = qr_total
        return result

    def read_boxes(self, image):
        polys = self.detector.predict(image)[0].json['res']['dt_polys']
        boxes = [[min(x), min(y), max(x), max(y)] for x, y in (zip(*p) for p in polys)]
        return rerecognize({'rec_polys': polys, 'rec_boxes': boxes}, image, self.recognizer)

if __name__=='__main__':
    import argparse,contextlib,json,sys
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image',type=Path)
    args=parser.parse_args()
    with contextlib.redirect_stdout(sys.stderr):
        output=ReceiptPredictor()(args.image)
    print(json.dumps(output,ensure_ascii=False,indent=2))
