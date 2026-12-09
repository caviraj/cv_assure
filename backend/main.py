"""Local FastAPI application for the analyst dashboard.

Binds to loopback, serves the pre-built frontend when present, and never reaches the network.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.routes import router

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend" / "dist"


def create_app() -> FastAPI:
    app = FastAPI(
        title="cv-assure",
        version="0.1.0",
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
    )
    app.include_router(router)

    if FRONTEND_DIR.is_dir():
        assets = FRONTEND_DIR / "assets"
        if assets.is_dir():
            app.mount("/assets", StaticFiles(directory=assets), name="assets")

        @app.get("/", include_in_schema=False)
        def index():
            page = FRONTEND_DIR / "index.html"
            if not page.is_file():
                return JSONResponse({"detail": "frontend build missing"}, status_code=404)
            return FileResponse(page)

        @app.get("/{path:path}", include_in_schema=False)
        def spa(path: str):
            # Never let the SPA fallback swallow API 404s or file-like paths: a request such
            # as ``/api/image/..%2F..%2Fann.json`` is decoded to ``/ann.json`` before routing,
            # and answering it with index.html would turn a refused traversal into a 200.
            if path.startswith("api/") or Path(path).suffix:
                return JSONResponse({"detail": "Not Found"}, status_code=404)
            candidate = (FRONTEND_DIR / path).resolve()
            if candidate.is_file() and str(candidate).startswith(str(FRONTEND_DIR)):
                return FileResponse(candidate)
            return FileResponse(FRONTEND_DIR / "index.html")

    return app


app = create_app()
