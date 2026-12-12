"""Self-contained account and session handling for the hosted platform.

No external identity provider, no network calls: users, password hashes and sessions live in
a local SQLite database, so the exact same auth flow works in a container and on an
air-gapped laptop.

Passwords are hashed with ``hashlib.scrypt`` and a per-user random salt; session tokens are
random and only their SHA-256 is persisted, so a database read cannot mint a valid cookie.
All state is local to the deployment.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field

SESSION_COOKIE = "cv_session"
SESSION_TTL_SECONDS = 7 * 24 * 60 * 60

_SCRYPT_N = 2**14
_SCRYPT_R = 8
_SCRYPT_P = 1
_SCRYPT_DKLEN = 32

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id            TEXT PRIMARY KEY,
    email         TEXT NOT NULL UNIQUE,
    name          TEXT NOT NULL DEFAULT '',
    organization  TEXT NOT NULL DEFAULT '',
    password_hash TEXT NOT NULL,
    created_at    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    token_hash TEXT PRIMARY KEY,
    user_id    TEXT NOT NULL,
    created_at INTEGER NOT NULL,
    expires_at INTEGER NOT NULL,
    FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_sessions_user ON sessions (user_id);
"""

_schema_lock = threading.Lock()
_schema_ready: set[str] = set()


class AuthError(ValueError):
    """A client-visible authentication problem with an HTTP status."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


# ---------------------------------------------------------------------------
# storage
# ---------------------------------------------------------------------------
def _database_path() -> Path:
    configured = os.environ.get("CV_ASSURE_AUTH_DB", "").strip()
    return Path(configured) if configured else Path(".cv_assure_auth.db")


def _connect() -> sqlite3.Connection:
    path = _database_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=15)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA foreign_keys=ON")
    except sqlite3.DatabaseError:
        pass
    key = str(path.resolve())
    if key not in _schema_ready:
        with _schema_lock:
            if key not in _schema_ready:
                connection.executescript(_SCHEMA)
                connection.commit()
                _schema_ready.add(key)
    return connection


@contextmanager
def _db() -> Iterator[sqlite3.Connection]:
    connection = _connect()
    try:
        yield connection
        connection.commit()
    finally:
        connection.close()


def _hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        dklen=_SCRYPT_DKLEN,
    )
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${salt.hex()}${digest.hex()}"


def _verify_password(stored: str, password: str) -> bool:
    try:
        scheme, n, r, p, salt_hex, digest_hex = stored.split("$", 5)
        if scheme != "scrypt":
            return False
        candidate = hashlib.scrypt(
            password.encode("utf-8"),
            salt=bytes.fromhex(salt_hex),
            n=int(n),
            r=int(r),
            p=int(p),
            dklen=len(bytes.fromhex(digest_hex)),
        )
        return hmac.compare_digest(candidate.hex(), digest_hex)
    except (ValueError, MemoryError):
        return False


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _public_user(row: sqlite3.Row | dict[str, Any]) -> dict[str, Any]:
    return {
        "id": str(row["id"]),
        "email": str(row["email"]),
        "name": str(row["name"] or ""),
        "organization": str(row["organization"] or ""),
        "created_at": str(row["created_at"] or ""),
    }


# ---------------------------------------------------------------------------
# account operations
# ---------------------------------------------------------------------------
def _normalise_email(email: str) -> str:
    return (email or "").strip().lower()


def _validate_credentials(email: str, password: str) -> None:
    if not _EMAIL_RE.match(email):
        raise AuthError("Enter a valid email address.")
    if len(password) < 8:
        raise AuthError("Password must be at least 8 characters.")
    if len(password) > 256:
        raise AuthError("Password is too long.")


def sign_up(
    *, email: str, password: str, name: str = "", organization: str = ""
) -> tuple[dict[str, Any], str]:
    normalized = _normalise_email(email)
    _validate_credentials(normalized, password)
    display_name = (name or "").strip() or normalized.split("@", 1)[0]
    org = (organization or "").strip()

    user_id = uuid.uuid4().hex
    created_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    password_hash = _hash_password(password)

    with _db() as connection:
        existing = connection.execute(
            "SELECT id FROM users WHERE email = ?", (normalized,)
        ).fetchone()
        if existing is not None:
            raise AuthError("An account with this email already exists.", 409)
        connection.execute(
            "INSERT INTO users (id, email, name, organization, password_hash, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (user_id, normalized, display_name, org, password_hash, created_at),
        )
        token = _create_session(connection, user_id)
        connection.commit()

    user = {
        "id": user_id,
        "email": normalized,
        "name": display_name,
        "organization": org,
        "created_at": created_at,
    }
    return user, token


def sign_in(*, email: str, password: str) -> tuple[dict[str, Any], str]:
    normalized = _normalise_email(email)
    if not normalized or not password:
        raise AuthError("Email and password are required.", 401)

    with _db() as connection:
        row = connection.execute(
            "SELECT * FROM users WHERE email = ?", (normalized,)
        ).fetchone()
        if row is None or not _verify_password(row["password_hash"], password):
            raise AuthError("Invalid email or password.", 401)
        token = _create_session(connection, str(row["id"]))
        connection.commit()
        return _public_user(row), token


def _create_session(connection: sqlite3.Connection, user_id: str) -> str:
    token = secrets.token_urlsafe(32)
    now = int(time.time())
    connection.execute(
        "INSERT INTO sessions (token_hash, user_id, created_at, expires_at)"
        " VALUES (?, ?, ?, ?)",
        (_token_hash(token), user_id, now, now + SESSION_TTL_SECONDS),
    )
    # Opportunistically drop expired sessions so the table stays small.
    connection.execute("DELETE FROM sessions WHERE expires_at < ?", (now,))
    return token


def resolve_session(token: str | None) -> dict[str, Any] | None:
    if not token:
        return None
    with _db() as connection:
        row = connection.execute(
            "SELECT users.*, sessions.expires_at AS session_expires_at"
            " FROM sessions JOIN users ON users.id = sessions.user_id"
            " WHERE sessions.token_hash = ?",
            (_token_hash(token),),
        ).fetchone()
        if row is None:
            return None
        if int(row["session_expires_at"]) < int(time.time()):
            connection.execute(
                "DELETE FROM sessions WHERE token_hash = ?", (_token_hash(token),)
            )
            connection.commit()
            return None
        return _public_user(row)


def sign_out(token: str | None) -> None:
    if not token:
        return
    with _db() as connection:
        connection.execute(
            "DELETE FROM sessions WHERE token_hash = ?", (_token_hash(token),)
        )
        connection.commit()


# ---------------------------------------------------------------------------
# request helpers
# ---------------------------------------------------------------------------
def _read_token(request: Request) -> str | None:
    cookie = request.cookies.get(SESSION_COOKIE)
    if cookie:
        return cookie
    header = request.headers.get("authorization") or ""
    if header.lower().startswith("bearer "):
        return header[7:].strip() or None
    return None


def current_user(request: Request) -> dict[str, Any] | None:
    return resolve_session(_read_token(request))


def require_user(request: Request) -> dict[str, Any]:
    user = current_user(request)
    if user is None:
        raise HTTPException(status_code=401, detail="Authentication required.")
    return user


def auth_required() -> bool:
    """Online deployments authenticate; a local loopback install does not."""
    public = os.environ.get("CV_ASSURE_PUBLIC_MODE", "0").strip().lower()
    disabled = os.environ.get("CV_ASSURE_AUTH_DISABLED", "0").strip().lower()
    public_on = public in ("1", "true", "yes", "on")
    disabled_on = disabled in ("1", "true", "yes", "on")
    return public_on and not disabled_on


def _set_session_cookie(response: Response, token: str, request: Request) -> None:
    response.set_cookie(
        SESSION_COOKIE,
        token,
        max_age=SESSION_TTL_SECONDS,
        httponly=True,
        samesite="lax",
        secure=request.url.scheme == "https",
        path="/",
    )


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------
auth_router = APIRouter(prefix="/api/auth", tags=["auth"])


class SignUpRequest(BaseModel):
    email: str = Field(min_length=3, max_length=320)
    password: str = Field(min_length=8, max_length=256)
    name: str = Field(default="", max_length=120)
    organization: str = Field(default="", max_length=160)


class SignInRequest(BaseModel):
    email: str = Field(min_length=3, max_length=320)
    password: str = Field(min_length=1, max_length=256)


@auth_router.post("/signup")
def signup(payload: SignUpRequest, request: Request) -> JSONResponse:
    try:
        user, token = sign_up(
            email=payload.email,
            password=payload.password,
            name=payload.name,
            organization=payload.organization,
        )
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
    response = JSONResponse({"user": user})
    _set_session_cookie(response, token, request)
    return response


@auth_router.post("/signin")
def signin(payload: SignInRequest, request: Request) -> JSONResponse:
    try:
        user, token = sign_in(email=payload.email, password=payload.password)
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
    response = JSONResponse({"user": user})
    _set_session_cookie(response, token, request)
    return response


@auth_router.post("/signout")
def signout(request: Request) -> JSONResponse:
    sign_out(_read_token(request))
    response = JSONResponse({"ok": True})
    response.delete_cookie(SESSION_COOKIE, path="/")
    return response


@auth_router.get("/me")
def me(request: Request) -> dict[str, Any]:
    return {"user": current_user(request), "auth_required": auth_required()}


__all__ = [
    "SESSION_COOKIE",
    "AuthError",
    "auth_required",
    "auth_router",
    "current_user",
    "require_user",
    "resolve_session",
    "sign_in",
    "sign_out",
    "sign_up",
]
