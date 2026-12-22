"""Recover item columns when a tax/discount cell precedes the product."""
import re
from analyze_paddle_ocr import alphabetic

AMOUNT = re.compile(r'\d{1,6}[.,]\d{2}(?!\d)')
HEADER = re.compile(r'цена|скидк|кассов|кол-во|итог|налич|оплат|сдача|кассир|сумма|ндс|терминал|адрес|инн', re.I)


def recover(groups, scores):
    for i, (group, score) in enumerate(zip(groups, scores)):
        if score < .4:
            continue
        cells = [x['text'].strip() for x in sorted(group['lines'], key=lambda x: x['x'])]
        if not cells or not AMOUNT.search(group['text']):
            continue
        # A separate pre-discount amount can sort before the product name.
        while len(cells) > 1 and re.fullmatch(r'(?:НДС\s*\d+%\s*)?\d+[.,]\d{2}', cells[0], re.I):
            cells.pop(0)
        text = ' '.join(cells)
        if re.match(r'^\d+[.,]\d{2}\s*[*×хx]', text, re.I) and i:
            above = [x['text'].strip() for x in groups[i-1]['lines']]
            names = [s for s in above if not HEADER.search(s) and len(alphabetic(s)) >= 5 and not AMOUNT.search(s)]
            if len(names) == 1:
                text = names[0] + ' ' + text
        if HEADER.search(text) or len(alphabetic(text)) < 5:
            continue
        if score < .5 and not re.search(r'\d[.,]\d{2}\s*[*×хx1]\s*=?', text, re.I):
            continue
        yield dict(group, text=text), score
