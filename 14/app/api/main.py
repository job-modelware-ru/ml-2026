from fastapi import FastAPI, Response
from fastapi.exceptions import RequestValidationError
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pathlib import Path
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from app.config.database import database_engine
from app.api.pipeline import router
from app.api.analytics import router as analytics_router
from app.db.documents import Conflict, Missing

app = FastAPI(title="Waybill Analyzer", version="0.10.0", docs_url=None, redoc_url=None,
              openapi_url="/api/openapi.json")
app.include_router(router)
app.include_router(analytics_router)
assets = Path("/app/swagger")
if assets.is_dir():
    app.mount("/api/docs-assets", StaticFiles(directory=assets), name="swagger-assets")


@app.get("/api/docs", include_in_schema=False)
def swagger():
    return get_swagger_ui_html(openapi_url=app.openapi_url, title="Waybill Analyzer API",
                               swagger_js_url="/api/docs-assets/swagger-ui-bundle.js",
                               swagger_css_url="/api/docs-assets/swagger-ui.css",
                               swagger_favicon_url="data:,",
                               swagger_ui_parameters={"validatorUrl": None, "persistAuthorization": False})


@app.exception_handler(RequestValidationError)
def invalid_request(_request, exc):
    return JSONResponse(status_code=422, content={"detail": {"code": "invalid_request", "fields": [
        {"location": list(e["loc"]), "type": e["type"]} for e in exc.errors()
    ]}})


@app.exception_handler(Conflict)
def conflict(_request, exc):
    return JSONResponse(status_code=409, content={"detail": {"code": str(exc)}})


@app.exception_handler(Missing)
@app.exception_handler(FileNotFoundError)
def not_found(_request, _exc):
    return JSONResponse(status_code=404, content={"detail": {"code": "record_or_artifact_not_found"}})


@app.exception_handler(SQLAlchemyError)
def unavailable(_request, _exc):
    return JSONResponse(status_code=503, content={"detail": {"code": "database_unavailable"}})


@app.exception_handler(OSError)
@app.exception_handler(ValueError)
def storage_unavailable(_request, _exc):
    return JSONResponse(status_code=503, content={"detail": {"code": "storage_unavailable"}})


@app.get("/api/health/live")
def live():
    return {"status": "ok"}


@app.get("/api/health/ready", responses={503: {"description": "Database is unavailable"}})
def ready(response: Response):
    try:
        with database_engine().connect() as connection:
            connection.execute(text("SELECT 1")).scalar_one()
    except SQLAlchemyError:
        response.status_code = 503
        return {"status": "unavailable", "database": "unavailable"}
    return {"status": "ready", "database": "ok"}
