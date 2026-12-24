"""Prepare anonymized UI fixtures and select the known Validation PDF for Docker E2E."""
from hashlib import sha256
import json
from pathlib import Path
import shutil
from uuid import uuid4

import pymupdf as fitz

from app.config.database import database_engine
from app.db.models import JobStatus
from app.db.pipeline import candidates, jobs, pages, runs, sources, validations, waybill_pages, waybills
from app.ml.validation import load_config
from app.storage import root
from app.worker.validation import build_validated
from stage10 import operation, request


VALUES = ["2024-02-29", "Демонстрационная модель", "Х999ХХ99", 100, 125, "25", "08:00", "12:00", 240, "Тестовый оператор"]


def fixture():
    source_id, job_id, run_id, bill_id = (uuid4() for _ in range(4))
    prefix = f"fixture/{source_id}"
    target = root() / prefix
    target.mkdir(parents=True)
    with fitz.open() as pdf:
        for index in range(2):
            sheet = pdf.new_page(width=687, height=481.8)
            sheet.draw_rect((24, 21, 663, 455), color=(.3, .38, .55), width=.8)
            sheet.draw_rect((24, 21, 663, 91), color=None, fill=(.91, .94, .98))
            sheet.insert_text((46, 57), "DIMOND MOTORS  /  REVIEW FIXTURE", fontsize=21, color=(.12, .21, .35))
            sheet.insert_text((47, 76), "ANONYMIZED UI CHECK    /    PAGE " + str(index+1), fontsize=10)
            for row, name in enumerate(("DATE", "VEHICLE", "REGISTRATION", "TRIP", "DISTANCE", "REVIEW")):
                top = 108 + 53*row
                sheet.draw_rect((45, top, 642, top+40), color=(.5, .56, .64), width=.55)
                sheet.draw_line((173, top), (173, top+40), color=(.5,.56,.64), width=.55)
                sheet.insert_text((57, top+24), name, fontsize=11, color=(.18,.27,.39))
                sheet.insert_text((188, top+24), ("29.02.2024" if row == 0 else "SAMPLE VALUE"), fontsize=14,
                                  color=(.13,.25,.58))
        pdf.save(target/"test.pdf")
        for index, sheet in enumerate(pdf, 1):
            sheet.get_pixmap(matrix=fitz.Matrix(5, 5)).save(target/f"page-{index}.png")
            if index == 1:
                sheet.get_pixmap(matrix=fitz.Matrix(5, 5), clip=fitz.Rect(182,112,290,142)).save(target/"crop.png")
    pdf_file = target/"test.pdf"
    file_hash = sha256(pdf_file.read_bytes()).hexdigest()
    source = "pdf-"+file_hash
    group = {"source_document_id":source, "waybill_id":"ui-test", "page_ids":["front","back"],
             "grouping_status":"complete", "warnings":[]}
    info = {"source_document_id":source, "group_id":"ui-test", "page_id":"front", "class_id":0, "class_name":"doc_date"}
    detect = [{**info, "detection_id": f"test-{n}", "confidence_group":group, "confidence": confidence,
               "bbox_xyxy": coords, "model_version":"ui-fixture"}
              for n, (group,confidence,coords) in enumerate((
                  ("primary",.91,[910,560,1450,710]),("candidate",.72,[1475,560,1840,710])
              ))]
    crop = {"detection_id":"test-0", "crop_id":"sample-crop"}
    rec = [{**info, "detection_id": f"test-{n}", "recognition_id": f"recognition-{n}",
            "crop_id":"sample-crop" if n == 0 else None, "raw_text": value, "recognition_confidence": None,
            "recognition_status":"recognized", "occupancy_status":"likely_filled", "model_version":"ui-fixture"}
           for n,value in enumerate(("29.02.2024","28.02.2024"))]
    classifications = [{"source_document_id":source, "page_id":side, "page_type":side,
                        "model_version":"ui-fixture"} for side in group["page_ids"]]
    report = {"source_document_id":source, "groups":[group], "page_model_status":"ready", "field_model_status":"ready",
              "text_model_status":"ready", "model_version":"ui-fixture", "processing_time_ms":0,
              "pages":[{"classification":classifications[0],"detector_status":"ready","detections":detect,
                        "crops":[crop],"recognitions":rec},
                       {"classification":classifications[1],"detector_status":"ready","detections":[],
                        "crops":[],"recognitions":[]}]}
    config = load_config()
    snapshot = build_validated(report,config)["waybills"][0]
    with database_engine().begin() as db:
        db.execute(sources.insert().values(id=source_id, original_name="Демонстрационный лист.pdf",
                                           storage_key=f"{prefix}/test.pdf", sha256=file_hash,
                                           size_bytes=pdf_file.stat().st_size,page_count=2))
        db.execute(jobs.insert().values(id=job_id,source_id=source_id,document_path=f"{prefix}/test.pdf",
                                        status=JobStatus.COMPLETED))
        db.execute(runs.insert().values(id=run_id,source_id=source_id,job_id=job_id,attempt=1,status="completed",
                                       pipeline_version="ui-fixture",recognition=report))
        db.execute(waybills.insert().values(id=bill_id,run_id=run_id,source_id=source_id,logical_key="ui-test",
                                           grouping_status="complete"))
        for index,classification in enumerate(classifications,1):
            page_id=uuid4()
            page_path=f"{prefix}/page-{index}.png"
            db.execute(pages.insert().values(id=page_id,run_id=run_id,source_id=source_id,page_index=index,
                                             width=3435,height=2409,dpi=300,classification=classification,
                                             storage_key=page_path,sha256=sha256((root()/page_path).read_bytes()).hexdigest()))
            db.execute(waybill_pages.insert().values(waybill_id=bill_id,page_id=page_id,run_id=run_id,position=index))
            if index == 1:
                for n,prediction in enumerate(snapshot["field_candidates"]["doc_date"]):
                    db.execute(candidates.insert().values(
                        id=uuid4(),run_id=run_id,waybill_id=bill_id,page_id=page_id,class_id=0,
                        detection_id=prediction["candidate_id"],recognition_id=prediction["recognition"]["recognition_id"],
                        normalization_id=prediction["normalization"]["normalization_id"],prediction=prediction,
                        crop_key=f"{prefix}/crop.png" if n == 0 else None,
                        crop_sha256=sha256((target/"crop.png").read_bytes()).hexdigest() if n == 0 else None))
        db.execute(validations.insert().values(id=uuid4(),waybill_id=bill_id,revision=0,version=config["version"],
                                               context={},reason="initial_automatic",snapshot=snapshot))
    return str(bill_id)


def main():
    report=json.loads(Path("/reference/result.json").read_bytes())
    digest=report["source_document_id"].removeprefix("pdf-")
    source=next(f for f in Path("/pdf").glob("*.pdf") if sha256(f.read_bytes()).hexdigest()==digest)
    output=Path("/metrics")
    shutil.copyfile(source,output/"validation-input.pdf")
    bill=fixture()
    # Leave only the date for the browser to resolve. All values are isolated test data.
    for index,value in enumerate(VALUES[1:],1):
        request("PATCH",f"/api/waybills/{bill}/fields/{index}",
                operation(index-1,action="add_value",value=value))
    (output/"fixture.json").write_text(json.dumps({"bill_id":bill}))
    print("Anonymized review fixture and isolated Validation input ready")


if __name__=="__main__":
    main()
