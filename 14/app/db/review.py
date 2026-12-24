from copy import deepcopy
from datetime import date, datetime, timezone
from uuid import UUID, uuid4

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import insert

from app.db.documents import Conflict, Missing, one
from app.db.pipeline import candidates, confirmed, events, runs, sources, validations, waybills
from app.db.results import ingest_context
from app.ml.field_schema import canonical_classes
from app.ml.validation import load_config
from app.worker.validation import build_validated, digest


CLASSES = canonical_classes()


def latest(db, bill_id):
    row = db.execute(sa.select(validations).where(validations.c.waybill_id == bill_id)
                     .order_by(validations.c.revision.desc()).limit(1)).mappings().one_or_none()
    if row is None:
        raise Missing("validation_not_found")
    return row


def logical_recognition(run, bill):
    raw = run["recognition"]
    groups = [g for g in raw["groups"] if g["waybill_id"] == bill["logical_key"]]
    pages = [p for p in raw["pages"] if p["classification"]["page_id"] in set(groups[0]["page_ids"])]
    return {**raw, "groups": groups, "pages": pages}


def review_without_history(recognition, base, context):
    return build_validated(recognition, load_config(), contexts={base: context})["waybills"][0]


def add_history(db, bill, source, recognition, context, snapshot):
    history = ingest_context(db, source["id"], recognition["source_document_id"])
    context.update(history)
    review = snapshot["field_review"]
    plate = review["vehicle_plate"].get("confirmed_value")
    if not plate:
        return
    context["confirmed_vehicle_id"] = plate
    context["confirmed_vehicle_plate"] = plate
    query = sa.select(waybills.c.id).where(waybills.c.id != bill["id"], waybills.c.vehicle_plate == plate,
                                          waybills.c.review_status == "confirmed").limit(101)
    related = db.execute(query).scalars().all()
    declared = context.get("continuity")
    if declared:
        previous_id = UUID(declared["previous_waybill_id"])
        previous = one(db, waybills, previous_id)
        if previous_id not in related:
            if (previous["id"] == bill["id"] or previous["vehicle_plate"] != plate
                    or previous["review_status"] != "confirmed"):
                raise ValueError("unverified_previous_waybill")
            related.append(previous_id)
        current_date = review["doc_date"].get("confirmed_value")
        intermediate = False
        if current_date and previous["doc_date"]:
            intermediate = db.execute(sa.select(sa.exists(sa.select(1).select_from(waybills).where(
                waybills.c.id.not_in([bill["id"], previous_id]), waybills.c.vehicle_plate == plate,
                waybills.c.review_status == "confirmed", waybills.c.doc_date > previous["doc_date"],
                waybills.c.doc_date < date.fromisoformat(current_date))))).scalar_one()
        context.update(contiguous_previous_waybill_id=str(previous_id),
                       intermediate_trips_excluded=declared["intermediate_trips_excluded"] and not intermediate,
                       odometer_replaced=declared["odometer_replaced"])
    for row in db.execute(sa.select(confirmed).where(confirmed.c.waybill_id.in_(related),
                                                      confirmed.c.confirmation_status == "confirmed")).mappings():
        name = CLASSES[row["class_id"]]
        record = history.setdefault("confirmed", {}).setdefault(row["waybill_id"], {})
        record[name] = row["value"]
    for ident, values in history.get("confirmed", {}).items():
        context.setdefault("previous_documents", []).append({
            "waybill_id": str(ident), "confirmed_vehicle_id": plate, "confirmed_vehicle_plate": plate,
            "doc_date": values.get("doc_date"), "confirmed_odometer_end": values.get("odometer_end"),
            "confirmed_values": values,
        })
    context["duplicate_search_complete"] = len(related) <= 100


def edit(db, bill_id, operator, kind, body):
    operation = UUID(body["operation_id"])
    db.execute(sa.text("SELECT pg_advisory_xact_lock(hashtextextended(:operation, 71))"),
               {"operation": str(operation)})
    bill = one(db, waybills, bill_id, lock=True)
    request_hash = digest({"kind": kind, "body": body})
    prior = db.execute(sa.select(events).where(events.c.id == operation)).mappings().one_or_none()
    if prior:
        if prior["waybill_id"] != bill_id or prior["request_hash"] != request_hash or prior["operator_id"] != operator:
            raise Conflict("operation_id_reused")
        previous = db.execute(sa.select(validations).where(validations.c.event_id == operation)).mappings().one()
        return present(previous, prior["payload"]["review_status"])
    if bill["revision"] != body["expected_revision"]:
        raise Conflict("stale_waybill_revision")
    if (bill["review_status"] == "confirmed") != (kind == "reopen"):
        raise Conflict("invalid_review_transition")
    validation = latest(db, bill_id)
    run = one(db, runs, bill["run_id"])
    source = one(db, sources, bill["source_id"])
    recognition = logical_recognition(run, bill)
    base = bill["logical_key"]
    context = {k: deepcopy(v) for k, v in validation["context"].items()
               if k in {"corrections", "confirmed_return_day_offset", "continuity"}}
    for key in ("confirmed_return_day_offset", "continuity"):
        if key in body and body[key] is not None:
            context[key] = body[key]
    now = datetime.now(timezone.utc)
    selected_id = None
    class_id = None
    correction = None
    if kind == "correction":
        class_id = body["class_id"]
        name = CLASSES[class_id]
        if body.get("selected_candidate_id"):
            selected_id = UUID(body["selected_candidate_id"])
            selected = one(db, candidates, selected_id)
            if selected["waybill_id"] != bill_id or selected["class_id"] != class_id:
                raise ValueError("candidate_ownership_mismatch")
        prior_field = validation["snapshot"]["field_review"][name]
        value = (selected["prediction"]["normalization"]["normalized_value"]
                 if selected_id and body["value"] is None else body["value"])
        correction = {"correction_id": str(operation), "waybill_id": base, "class_id": class_id, "class_name": name,
                      "previous_value": prior_field["effective_value"], "corrected_value": value,
                      "selected_candidate_id": selected["detection_id"] if selected_id else None,
                      "correction_reason": body["reason"], "operator_id": operator,
                      "created_at": now.isoformat(), "action": body["action"]}
        context.setdefault("corrections", []).append(correction)
    preliminary = review_without_history(recognition, base, context)
    add_history(db, bill, source, recognition, context, preliminary)
    snapshot = review_without_history(recognition, base, context)
    acknowledgements = body.get("acknowledge_warnings", [])
    if acknowledgements:
        context["warning_acknowledgements"] = [{"rule_code": code, "operator_id": operator,
                                                "created_at": now.isoformat()} for code in acknowledgements]
        snapshot = review_without_history(recognition, base, context)
    if kind == "confirm" and not snapshot["confirmation_readiness"]["can_confirm"]:
        raise Conflict("waybill_not_ready")
    snapshot["initial_validation_results"] = validation["snapshot"]["initial_validation_results"]
    status = "confirmed" if kind == "confirm" else "draft"
    revision = bill["revision"] + 1
    payload = {"reason": body["reason"], "review_status": status,
               "warning_acknowledgements": snapshot["confirmation_readiness"]["warning_acknowledgements"]}
    if correction:
        payload.update(correction=correction, previous_state=prior_field["confirmation_status"],
                       resulting_state=snapshot["field_review"][name]["confirmation_status"])
    if kind == "reopen":
        payload.update(previous_confirmed_revision=bill["confirmed_revision"],
                       previous_confirmed_by=bill["confirmed_by"],
                       previous_confirmed_at=bill["confirmed_at"].isoformat())
    if kind == "reconcile":
        prior_bill = one(db, waybills, UUID(body["previous_waybill_id"]))
        if prior_bill["source_id"] != bill["source_id"] or prior_bill["run_id"] == bill["run_id"]:
            raise ValueError("reconciliation_requires_same_source_different_run")
        payload.update(previous_waybill_id=str(prior_bill["id"]), previous_run_id=str(prior_bill["run_id"]))
    db.execute(events.insert().values(id=operation, waybill_id=bill_id, revision=revision, kind=kind,
                                      class_id=class_id, candidate_id=selected_id, operator_id=operator,
                                      request_hash=request_hash, payload=payload, created_at=now))
    if correction:
        field = snapshot["field_review"][name]
        projection = dict(candidate_id=selected_id, event_id=operation, value=field["confirmed_value"],
                          revision=revision, confirmation_status=field["confirmation_status"])
        db.execute(insert(confirmed).values(waybill_id=bill_id, class_id=class_id, **projection)
                   .on_conflict_do_update(index_elements=["waybill_id", "class_id"], set_=projection))
    id_ = uuid4()
    row = db.execute(validations.insert().values(id=id_, waybill_id=bill_id, event_id=operation, revision=revision,
                                                version=load_config()["version"], reason=kind, context=context,
                                                snapshot=snapshot).returning(validations)).mappings().one()
    confirmed_date = snapshot["field_review"]["doc_date"].get("confirmed_value")
    db.execute(waybills.update().where(waybills.c.id == bill_id).values(
        revision=revision, review_status=status, updated_at=now,
        confirmed_revision=revision if kind == "confirm" else None,
        confirmed_at=now if kind == "confirm" else None, confirmed_by=operator if kind == "confirm" else None,
        doc_date=date.fromisoformat(confirmed_date) if confirmed_date else None,
        vehicle_plate=snapshot["field_review"]["vehicle_plate"].get("confirmed_value"),
        has_errors=any(r["status"] == "failed" and r["severity"] == "error" for r in snapshot["validation_results"])))
    return present(row, status)


def present(row, status):
    return {"validation_id": row["id"], "waybill_id": row["waybill_id"], "revision": row["revision"],
            "review_status": status, "version": row["version"], "reason": row["reason"],
            "confirmation_readiness": row["snapshot"]["confirmation_readiness"],
            "field_review": row["snapshot"]["field_review"], "results": row["snapshot"]["validation_results"]}
