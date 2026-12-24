from collections import Counter


def edits(reference, predicted):
    """Levenshtein counts with ties resolved as substitution, deletion, insertion."""
    row = [(i, 0, 0, i) for i in range(len(predicted) + 1)]
    for i, expected in enumerate(reference, 1):
        next_row = [(i, 0, i, 0)]
        for j, actual in enumerate(predicted, 1):
            if expected == actual:
                next_row.append(row[j - 1])
                continue
            cost, s, d, ins = row[j - 1]
            dc, ds, dd, di = row[j]
            ic, is_, id_, ii = next_row[-1]
            next_row.append(min(((cost+1, s+1, d, ins), (dc+1, ds, dd+1, di),
                                 (ic+1, is_, id_, ii+1)), key=lambda v: v[0]))
        row = next_row
    _, s, d, i = row[-1]
    return {"substitutions": s, "deletions": d, "insertions": i}


def score(reference, text):
    if reference is None or reference == "":
        return {"exact": text == "", "chars": 0, "words": 0, "char_edits": {}, "word_edits": {}}
    words = reference.split()
    return {"exact": text == reference, "chars": len(reference), "words": len(words),
            "char_edits": edits(reference, text), "word_edits": edits(words, text.split())}


def aggregate(rows):
    filled = [r for r in rows if r["reference"]]
    empty = [r for r in rows if not r["reference"]]
    c, w = Counter(), Counter()
    for row in filled:
        c.update(row["score"]["char_edits"])
        w.update(row["score"]["word_edits"])
    chars = sum(r["score"]["chars"] for r in filled)
    words = sum(r["score"]["words"] for r in filled)
    found_empty = sum(r["status"] in {"empty", "ok"} and r["text"] == "" for r in empty)
    exact = sum(r["score"]["exact"] and r["status"] != "missing" for r in filled)
    all_exact = exact + found_empty
    return {"n": len(rows), "filled": len(filled), "empty": len(empty), "characters": chars, "words": words,
            "cer": sum(c.values()) / chars if chars else None,
            "wer": sum(w.values()) / words if words else None,
            "exact_match": exact / len(filled) if filled else None,
            "all_exact_match": all_exact / len(rows) if rows else None,
            "char_edits": {k: c[k] for k in ("substitutions", "deletions", "insertions")},
            "word_edits": {k: w[k] for k in ("substitutions", "deletions", "insertions")},
            "filled_no_text": sum(not r["text"] for r in filled),
            "empty_with_text": sum(bool(r["text"]) for r in empty),
            "empty_accuracy": found_empty / len(empty) if empty else None,
            "missing": sum(r["status"] == "missing" for r in rows),
            "errors": sum(r["status"] in {"error", "invalid_image"} for r in rows)}
