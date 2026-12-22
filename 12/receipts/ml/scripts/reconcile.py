"""Select among complete OCR readings using an independently decoded total."""
from decimal import Decimal, InvalidOperation


def balanced(items, total):
    if not items or not total:
        return False
    try:
        values = [Decimal(str(item.get('sum'))) for item in items]
        return all(v.is_finite() and v > 0 for v in values) and sum(values) == Decimal(total)
    except InvalidOperation:
        return False


def reconcile(combined, primary, secondary, total):
    if not total or balanced(combined['items'], total):
        return combined
    for alternative in (primary, secondary):
        if balanced(alternative['items'], total):
            items = []
            for original in alternative['items']:
                item = original.copy()
                if item.get('price') and item.get('quantity'):
                    calculated = Decimal(item['price']) * Decimal(item['quantity'])
                    if abs(calculated - Decimal(item['sum'])) > Decimal('0.01'):
                        item['raw_price'] = item['price']
                        item['price'] = None
                        item['price_inferred'] = False
                items.append(item)
            return dict(alternative, items=items, selection='qr_total')
    return combined
