from dataclasses import dataclass
from typing import Sequence

from app.ml.page_classifier import PAGE_TYPES, PagePrediction


@dataclass(frozen=True)
class GroupingWarning:
    code: str
    reason: str


@dataclass(frozen=True)
class WaybillGroup:
    source_document_id: str
    waybill_id: str
    page_ids: tuple[str, ...]
    front_page_id: str | None
    back_page_id: str | None
    grouping_status: str
    grouping_method: str
    warnings: tuple[GroupingWarning, ...]


class WaybillGrouper:
    method = "adjacent_classified_pages_v1"

    def group(self, source_document_id: str, pages: Sequence[PagePrediction]) -> list[WaybillGroup]:
        indices = [p.page_index for p in pages]
        if (not source_document_id or indices != sorted(set(indices))
                or len({p.page_id for p in pages}) != len(pages)
                or any(p.source_document_id != source_document_id or p.page_type not in PAGE_TYPES
                       or not p.page_id or p.page_index < 1 for p in pages)):
            raise ValueError("Expected unique ordered pages from one source document")

        def neighbor(position: int, step: int) -> str | None:
            adjacent = position + step
            if 0 <= adjacent < len(pages) and pages[adjacent].page_index == pages[position].page_index + step:
                return pages[adjacent].page_type
            return None

        groups = []
        cursor = 0
        while cursor < len(pages):
            page = pages[cursor]
            role = page.page_type
            previous, following = neighbor(cursor, -1), neighbor(cursor, 1)
            members = (page,)
            front = page.page_id if role == "front" else None
            back = page.page_id if role == "back" else None
            reasons = []
            if role == "front" and following == "back":
                second = pages[cursor + 1]
                members, back = (page, second), second.page_id
                if previous == "front":
                    reasons.append("repeated_front")
                if neighbor(cursor + 1, 1) == "back":
                    reasons.append("repeated_back")
                status = "ambiguous" if reasons else "complete"
            elif role == "unknown":
                status = "unknown"
                reasons.append("unknown_page")
            else:
                if role in (previous, following):
                    reasons.append(f"repeated_{role}")
                if (role == "front" and following == "unknown") or (role == "back" and previous == "unknown"):
                    reasons.append("unknown_interrupts_pair")
                if ((role == "front" and previous == "back" and neighbor(cursor - 1, -1) != "front")
                        or (role == "back" and following == "front" and neighbor(cursor + 1, 1) != "back")):
                    reasons.append("back_before_front")
                status = "ambiguous" if reasons else "incomplete"
                reasons.append("missing_back" if role == "front" else "missing_front")
            groups.append(WaybillGroup(
                source_document_id, f"{source_document_id}:{page.page_index:04d}",
                tuple(p.page_id for p in members), front, back, status, self.method,
                tuple(GroupingWarning("V011", reason) for reason in reasons),
            ))
            cursor += len(members)
        return groups
