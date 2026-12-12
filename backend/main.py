"""Local and hosted FastAPI application for the cv-assure web platform.

Supports both air-gapped loopback serving and public containerized mode
(``CV_ASSURE_PUBLIC_MODE=1``), booting cleanly even before any report exists.

In hosted mode every data endpoint requires an authenticated session; a loopback install
remains open so the offline CLI/dashboard workflow is unchanged.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.auth import auth_required, auth_router, current_user
from backend.routes import ScanSession, router

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend" / "dist"

# Always reachable so the app can render before a session exists.
_EXEMPT_API = {"/api/status", "/api/health"}
_EXEMPT_PREFIXES = ("/api/auth/", "/api/docs", "/api/openapi.json")


def create_app() -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        session: ScanSession | None = getattr(app.state, "cv_session", None)
        if session is not None:
            session.cleanup()

    app = FastAPI(
        title="cv-assure",
        version="2.0.0",
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
        lifespan=lifespan,
    )
    app.state.cv_session = ScanSession()
    app.include_router(auth_router)
    app.include_router(router)

    @app.middleware("http")
    async def enforce_auth(request: Request, call_next):
        path = request.url.path
        if (
            request.method != "OPTIONS"
            and auth_required()
            and path.startswith("/api/")
            and path not in _EXEMPT_API
            and not path.startswith(_EXEMPT_PREFIXES)
        ):
            if current_user(request) is None:
                return JSONResponse(
                    {"detail": "Authentication required."}, status_code=401
                )
        return await call_next(request)

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault(
            "Permissions-Policy", "camera=(), microphone=(), geolocation=()"
        )
        return response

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
