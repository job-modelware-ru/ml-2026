"""Match independent OCR predictions one-to-one, preserving repeated items."""
from rapidfuzz.fuzz import ratio
from analyze_paddle_ocr import alphabetic


def merge(primary, secondary):
    items = list(primary['items'])
    available = set(range(len(items)))
    for candidate in secondary['items']:
        if not candidate['price']:
            continue
        def score(i):
            item = items[i]
            similarity = ratio(alphabetic(item['raw_name']), alphabetic(candidate['raw_name']))
            return similarity + 40 * (item['price'] == candidate['price'])
        index = max(available, key=score, default=None)
        if index is not None and score(index) >= 55:
            available.remove(index)
            item = items[index]
            if not item['price'] or (item['price'] == candidate['price'] and
                    (candidate['catalog_similarity'] or 0) > max(.75, item['catalog_similarity'] or 0)):
                if not item['price']:
                    items[index] = candidate
                else:
                    # Better spelling alone is no reason to overwrite measured totals.
                    fields = ('name', 'raw_name', 'name_source', 'catalog_similarity')
                    items[index] = {**item, **{key: candidate[key] for key in fields}}
        elif candidate['line_score'] >= .75 and candidate['catalog_similarity'] and candidate['catalog_similarity'] >= .75:
            if not any(x['price'] == candidate['price'] for x in primary['items']):
                items.append(candidate)
    return {'items': items}
