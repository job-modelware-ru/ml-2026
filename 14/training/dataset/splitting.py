from collections import Counter, defaultdict
from itertools import combinations
import hashlib
import re
import unicodedata


SPLITS = ("train", "val", "test")
PLATE_ALPHABET = str.maketrans("АВЕКМНОРСТУХ", "ABEKMHOPCTYX")


def plate_key(value):
    normalized = unicodedata.normalize("NFKC", value).upper().translate(PLATE_ALPHABET)
    return re.sub(r"[^A-Z0-9]", "", normalized)


def groups_for_pages(pages, linked_documents=()):
    documents = sorted({page["document"] for page in pages})
    parent = {document: document for document in documents}

    def root(document):
        while parent[document] != document:
            document = parent[document]
        return document

    def link(left, right):
        first, second = sorted((root(left), root(right)))
        parent[second] = first

    by_plate = {}
    for page in pages:
        for field in page["fields"]:
            if field["class_name"] != "vehicle_plate" or not field["transcription"]:
                continue
            token = plate_key(field["transcription"])
            if token:
                link(page["document"], by_plate.setdefault(token, page["document"]))
    for series in linked_documents:
        if not isinstance(series, list) or len(series) < 2 or not set(series) <= set(documents):
            raise ValueError("Invalid group of linked source documents")
        for document in series[1:]:
            link(series[0], document)
    groups = defaultdict(list)
    for page in pages:
        groups[root(page["document"])].append(page)
    return dict(groups)


def metrics(pages):
    return {
        "documents": len({page["document"] for page in pages}),
        "pages": len(pages),
        "page_types": dict(Counter(page["page_type"] for page in pages)),
        "classes": dict(Counter(f["class_name"] for page in pages for f in page["fields"])),
        "filled_ocr": dict(Counter(f["class_name"] for page in pages for f in page["fields"]
                                   if f["state"] == "filled")),
        "states": dict(Counter(f["state"] for page in pages for f in page["fields"])),
        "text_types": dict(Counter(f["text_type"] for page in pages for f in page["fields"])),
        "review_pages": sum(bool(page["review_notes"]) for page in pages),
    }


def choose_split(groups, class_names, seed):
    keys = sorted(groups)
    if len(keys) < 3:
        raise ValueError("Fewer than three independent groups; a three-way split would leak")
    all_pages = [page for group in keys for page in groups[group]]
    total = len(all_pages)
    names = set(class_names)
    options = []
    for train_count in range(len(keys) - 2, max(0, len(keys) - 5), -1):
        remaining_count = len(keys) - train_count
        for val_count in sorted({remaining_count // 2, (remaining_count + 1) // 2}):
            test_count = remaining_count - val_count
            best = None
            for train in combinations(keys, train_count):
                remainder = [key for key in keys if key not in train]
                for val in combinations(remainder, val_count):
                    test = tuple(key for key in remainder if key not in val)
                    assignment = dict(zip(SPLITS, (train, val, test), strict=True))
                    summary = {split: metrics([p for group in batch for p in groups[group]])
                               for split, batch in assignment.items()}
                    held = [summary["val"], summary["test"]]
                    score = (
                        len(names - summary["train"]["classes"].keys()),
                        sum(s["review_pages"] for s in held),
                        sum(len(names - s["classes"].keys()) for s in held),
                        sum(len(names - s["filled_ocr"].keys()) for s in held),
                        sum(2-len(s["page_types"]) for s in summary.values()),
                        abs(summary["val"]["pages"] - summary["test"]["pages"]),
                        abs(summary["train"]["pages"] / total - 0.70),
                        hashlib.sha256(f"{seed}:{assignment}".encode()).hexdigest(),
                    )
                    if best is None or score < best[0]:
                        best = (score, assignment, summary)
            options.append(best)
    options.sort(key=lambda option: option[0])
    return options[0][1], [{
        "groups": {split: len(batch) for split, batch in assignment.items()},
        "metrics": summary,
    } for _, assignment, summary in options]
