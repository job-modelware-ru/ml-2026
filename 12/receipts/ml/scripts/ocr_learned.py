"""Extract receipt items using a trained OCR-line classifier and train-only catalog."""
import argparse, json, re, statistics
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path
import joblib
from rapidfuzz import process, fuzz
from analyze_paddle_ocr import alphabetic
from ocr_grouping import line_groups
from receipt_common import ML, normalize_name, normalize_sum
MONEY = re.compile(r'(?<!\d)(\d{1,6}\s*[.,]\s*\d{2})(?!\d|\s*(?:мг|кг|мл|mg)\b)', re.I)
from train_ocr_lines import rows

MODEL=ML/'models/ocr-lines.joblib'

def table_rows(groups):
    """Read name, count and extended amount when the header omits unit price."""
    result = {}
    active = False
    for i, group in enumerate(groups):
        text = group['text'].casefold()
        if re.search(r'кол[-. ]*во', text):
            active = 'цен' not in text and bool(re.search(r'су[мн]{2}а', text))
            continue
        if not active:
            continue
        if re.search(r'^(итог|всего|подытог|к оплате)', text):
            break
        cells = [part['text'].strip() for part in sorted(group['lines'], key=lambda p: p['x'])]
        if len(cells) < 3 or not re.fullmatch(r'[1-9]\d?', cells[-2]):
            continue
        if not re.fullmatch(r'\d{1,6}(?:\s\d{3})?[.,]\d{2}', cells[-1]):
            continue
        name = ' '.join(cells[:-2])
        count = int(cells[-2])
        amount = Decimal(normalize_sum(cells[-1]))
        price = (amount / count).quantize(Decimal('.01'))
        if price * count == amount and len(alphabetic(name)) >= 3:
            result[i] = f'{name} {price}*{count} ={amount}'
    return result


def choose_variant(raw, match, bundle):
    """Break alphabetic ties using the digits and punctuation actually read."""
    if not match:
        return match
    if '_variants' not in bundle:
        variants = {}
        for candidate in bundle['catalog']:
            variants.setdefault(alphabetic(candidate), []).append(candidate)
        bundle['_variants'] = variants
    options = bundle['_variants'][alphabetic(match[0])]
    if len(options) == 1:
        return match
    normalized = normalize_name(raw)
    best = max(options, key=lambda candidate: fuzz.ratio(normalized, candidate))
    return best, match[1], match[2]


def pack_sizes(text):
    scales = {'кг': 1000, 'г': 1, 'мг': Decimal('.001'), 'л': 1000, 'мл': 1}
    return {('volume' if unit.endswith('л') else 'mass', Decimal(value.replace(',', '.')) * scales[unit])
            for value, unit in re.findall(r'(\d+(?:[.,]\d+)?)\s*(кг|мг|г|мл|л)\b', text.casefold())}


def predict(row,height,bundle,threshold=.5,catalog_threshold=65, *, recover_empty=False, spacing=.6):
    groups=line_groups(row,height,spacing)
    if not groups:return {'items':[]}
    probs=bundle['model'].predict_proba([g['text'] for g in groups])[:,1]
    items = parse_groups(groups, probs, bundle, threshold, catalog_threshold)
    if not items and recover_empty and threshold == .5:
        from recover_items import recover
        for group, score in recover(groups, probs):
            for item in parse_groups([group], [score], bundle, .4, catalog_threshold):
                if item['sum'] and Decimal(item['sum']) > 0:
                    item.update(name=item['raw_name'], name_source='ocr', catalog_similarity=None,
                                recovered=True)
                    items.append(item)
    return {'items': items}


def parse_groups(groups, probs, bundle, threshold, catalog_threshold):
    catalog=bundle['catalog']; items=[]
    gaps=[groups[i+1]['median_y']-groups[i]['median_y'] for i in range(len(groups)-1)]
    typical_gap=statistics.median(gaps) if gaps else 0
    table = table_rows(groups)
    for index,(group,prob) in enumerate(zip(groups,probs)):
        if prob < threshold and index not in table: continue
        text=table.get(index, group['text'])
        if index - 1 in table and not MONEY.search(text):
            continue
        if re.match(r'^\s*\d+\s*шт\.?\s*[xх×*]', text, re.I):
            continue
        if not MONEY.search(text) and index+1<len(groups):
            nxt=groups[index+1]; numeric=nxt['text']
            numeric = re.sub(r'\bНДС\s*\d+\s*%', '', numeric, flags=re.I)
            numeric = re.sub(r'(?<=\d)\s*(шт|кг)\.?', '', numeric, flags=re.I)
            if nxt['median_y']-group['median_y'] <= typical_gap*1.6 and MONEY.search(numeric) and not re.search(r'[а-яА-ЯёЁa-wyzA-WYZ]',numeric):
                text += ' ' + numeric
        text=re.sub(r'^(?:ТОВАР[. :]*|НДС\s*\d+%\s*)+', '', text, flags=re.I)
        # A lost multiplication sign can join the price and weight/count.
        text = re.sub(r'(\d+[.,]\d{2})(\d[.,]\d{3}|[1-9])(?=\s*=)', r'\1*\2', text)
        text = re.sub(r'(\d+[.,]\d{2})1(?![\d.,])', r'\1*1', text)
        matches = list(MONEY.finditer(text))
        prefix = text[:matches[0].start()].strip() if matches else text.strip()
        name = re.sub(r'(?<![\w.,])\d+(?:[.,]\d+)?\s*(?:шт\.?|кг)?\s*[xх×*]$', '', prefix, flags=re.I).strip(' :*-')
        query=alphabetic(name)
        if len(query)<3: continue
        match=process.extractOne(query,catalog,processor=alphabetic,scorer=fuzz.ratio,score_cutoff=catalog_threshold)
        raw_name=name

        values=[normalize_sum(re.sub(r'\s+', '', m.group())) for m in matches]
        if values:
            candidates = bundle.get('by_price', {}).get(values[0], [])
            priced = process.extractOne(query, candidates, processor=alphabetic, scorer=fuzz.ratio, score_cutoff=55)
            if priced and (not match or priced[1] >= match[1] - 8):
                match = priced
        match = choose_variant(raw_name, match, bundle)
        if match:
            observed, proposed = pack_sizes(raw_name), pack_sizes(match[0])
            if observed and proposed and observed.isdisjoint(proposed):
                match = None
            else:
                name = match[0]
        q=re.search(r'[xх*×]\s*(\d+(?:[.,]\d+)?)(?![\d.,а-яёa-z])',text[matches[0].start():],re.I) if matches else None
        if not q and matches:
            q=re.search(r'(?<![\w.,])(\d+(?:[.,]\d+)?)\s*[xх*×]\s*$',text[:matches[0].start()],re.I)
        quantity=q.group(1).replace(',','.') if q else None
        quantity_inferred=False
        price=values[0] if values else None
        total=values[-1] if len(values)>1 else None
        sum_inferred=False
        if quantity is None and price and total and Decimal(price) > 0:
            count = Decimal(total) / Decimal(price)
            if 2 <= count <= 100 and count == count.to_integral_value():
                quantity = str(int(count))
                quantity_inferred = True
        if quantity is None and price is not None and (total is None or total == price):
            quantity = '1'
            quantity_inferred=True
            if total is None:
                total = price
                sum_inferred=True
        if price and quantity and total is None:
            try:
                total=str((Decimal(price)*Decimal(quantity)).quantize(Decimal('.01')))
                sum_inferred=True
            except InvalidOperation: pass
        if price and total and quantity and Decimal(price) > 0:
            # An OCR multiplication symbol sometimes precedes the extended amount.
            ratio = Decimal(total) / Decimal(price)
            if ratio == ratio.to_integral_value() and 1 <= ratio <= 100 and (
                Decimal(quantity) == Decimal(total) or quantity == f'{int(ratio)}1'
            ) and Decimal(quantity) != ratio:
                quantity = str(int(ratio))
                quantity_inferred = True
        items.append({'price_inferred':index in table,'name':name,'quantity':quantity,'price':price,'sum':total,'raw_name':raw_name,'name_source':'catalog' if match else 'ocr','quantity_inferred':quantity_inferred,'sum_inferred':sum_inferred,'line_score':round(float(prob),3),'catalog_similarity':round(match[1]/100,3) if match else None})
    return items

def extract_items(row, vision, height, bundle, threshold, catalog_threshold, total=None):
    from merge_ocr import merge
    from reconcile import balanced, reconcile

    def read(spacing):
        primary = predict(row, height, bundle, threshold, catalog_threshold, spacing=spacing)
        if vision is None:
            return primary
        other = predict(vision, height, bundle, threshold, catalog_threshold, spacing=spacing)
        return reconcile(merge(primary, other), primary, other, total)

    result = read(.6)
    if not balanced(result['items'], total):
        for spacing in (.35, .45, .75):
            alternate = read(spacing)
            if balanced(alternate['items'], total):
                return dict(alternate, selection='qr_spacing')
            if not result['items'] and any(i['sum'] for i in alternate['items']):
                result = alternate
            if not total:
                break
    if not result['items']:
        for source in (row, vision):
            if source is not None:
                result = predict(source, height, bundle, threshold, catalog_threshold, recover_empty=True)
                if result['items']:
                    break
    return result


def evaluate(bundle,threshold,catalog_threshold,output,ocr_path,vision_path=None,qr=False):
    data={r['image_id']:r for r in rows(ML/'data/processed/receipt-ocr-ru-quantity-price/validation.jsonl')}
    ocr=list(rows(ocr_path)); predictions=[]
    if vision_path:
        from merge_ocr import merge
        vision = {r['image_id']: r for r in rows(vision_path)}
        if len(ocr) != len(data) or set(vision) != set(data) or {r['image_id'] for r in ocr} != set(data):
            raise ValueError('Expected complete aligned validation OCR files')
    if qr:
        import subprocess
        from receipt_common import RAW
        from reconcile import reconcile
        if not vision_path:
            raise ValueError('QR selection requires both OCR files')
        totals = subprocess.check_output([ML/'models/receipt-total', *(RAW/r['image'] for r in data.values())], text=True)
        totals = dict(zip(data, totals.splitlines(), strict=True))
    for row in ocr:
        key = row['image_id']
        total = totals[key] if qr else '-'
        pred = extract_items(row, vision[key] if vision_path else None, data[key]['height'],
                             bundle, threshold, catalog_threshold, None if total == '-' else total)
        predictions.append({'image_id':row['image_id'],**pred})
    metrics = score_items(predictions, data)
    metrics.update(train_ocr_receipts=bundle['receipts'], threshold=threshold, catalog_threshold=catalog_threshold)
    if qr: metrics['qr_selection'] = True
    if vision_path: metrics['secondary_ocr'] = 'Apple Vision'
    output.write_text(json.dumps(metrics,ensure_ascii=False,indent=2)+'\n'); output.with_suffix('.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in predictions));print(json.dumps(metrics,ensure_ascii=False,indent=2))

def score_items(predictions, data):
    c = Counter()
    for pred in predictions:
        gold = data[pred['image_id']]
        actual=pred['items']; expected=gold['target']['items']; c['gold']+=len(expected); c['predicted']+=len(actual)
        def norm(v,field):
            if v is None:return None
            if field=='name':return normalize_name(v)
            try:return str(Decimal(str(v).replace(',','.')).normalize())
            except InvalidOperation:return None
        for field in ('name','quantity','price','sum'):
            a=Counter(filter(None,(norm(x.get(field),field) for x in actual))); b=Counter(filter(None,(norm(x.get(field),field) for x in expected))); c[field]+=sum((a&b).values())
        def pairs(items):
            values = ((norm(item.get('name'), 'name'), norm(item.get('sum'), 'sum')) for item in items)
            return Counter(pair for pair in values if all(pair))
        c['name_sum'] += sum((pairs(actual) & pairs(expected)).values())
        def key(x):
            v=tuple(norm(x.get(f),f) for f in ('name','quantity','price','sum'))
            return v if all(v) else None
        actual_keys=list(map(key,actual)); gold_keys=list(map(key,expected))
        c['full_row']+=sum((Counter(filter(None,actual_keys))&Counter(filter(None,gold_keys))).values())
        if all(actual_keys) and all(gold_keys) and Counter(actual_keys)==Counter(gold_keys): c['exact_receipts']+=1
    metrics={'receipts':len(predictions),'gold_items':c['gold'],'predicted_items':c['predicted'],'exact_receipts':c['exact_receipts'],'fields':{}}
    for f in ('name','quantity','price','sum','name_sum','full_row'):
        n=c[f]; p=n/max(1,c['predicted']); r=n/max(1,c['gold']); metrics['fields'][f]={'matches':n,'precision':p,'recall':r,'f1':2*p*r/(p+r) if p+r else 0}
    return metrics


def main():
    p=argparse.ArgumentParser();p.add_argument('image',nargs='?',type=Path);p.add_argument('--qr',action='store_true');p.add_argument('--vision',type=Path);p.add_argument('--evaluate',action='store_true');p.add_argument('--threshold',type=float,default=.5);p.add_argument('--catalog-threshold',type=float,default=65);p.add_argument('--output',type=Path,default=ML/'reports/ocr_learned_validation.json');p.add_argument('--ocr',type=Path,default=ML/'reports/paddleocr_validation.jsonl');p.add_argument('--recognizer',choices=('v5','v6'),default='v5');p.add_argument('--model',type=Path,default=MODEL);a=p.parse_args();bundle=joblib.load(a.model)
    if a.evaluate:return evaluate(bundle,a.threshold,a.catalog_threshold,a.output,a.ocr,a.vision,a.qr)
    if not a.image:p.error('image required')
    import os
    os.environ.setdefault('PADDLE_PDX_CACHE_HOME',str(ML/'models/paddleocr-cache'))
    os.environ.setdefault('PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK','True')
    from PIL import Image
    if a.recognizer == 'v6':
        import cv2
        from paddleocr import TextDetection
        from rerecognize_v6 import load_recognizer, rerecognize
        detector=TextDetection(model_name='PP-OCRv5_mobile_det',limit_side_len=736,limit_type='min',device='cpu',cpu_threads=4,enable_mkldnn=False)
        detected=detector.predict(str(a.image))[0].json['res']
        polys=detected['dt_polys']
        boxes=[[float(min(pt[0] for pt in p)),float(min(pt[1] for pt in p)),float(max(pt[0] for pt in p)),float(max(pt[1] for pt in p))] for p in polys]
        row={'rec_polys':polys,'rec_boxes':boxes}
        row=rerecognize(row,cv2.imread(str(a.image)),load_recognizer())
    else:
        from paddleocr import PaddleOCR
        ocr=PaddleOCR(text_detection_model_name='PP-OCRv5_mobile_det',text_recognition_model_name='eslav_PP-OCRv5_mobile_rec',text_det_limit_side_len=736,text_det_limit_type='min',use_doc_orientation_classify=False,use_doc_unwarping=False,use_textline_orientation=False,device='cpu',cpu_threads=4,enable_mkldnn=False)
        row=ocr.predict(str(a.image))[0].json['res']
    with Image.open(a.image) as image: height=image.height
    print(json.dumps(predict(row,height,bundle,a.threshold,a.catalog_threshold),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
