"""FastAPI dependencies for authentication and database sessions."""

from __future__ import annotations

import base64
import binascii
from collections.abc import AsyncGenerator
from pathlib import Path

import jwt
import structlog
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.ext.asyncio import AsyncSession

from api.config import settings
from core.db.session import get_async_session

logger = structlog.get_logger()

security = HTTPBearer(auto_error=False)

# Claims must be short, printable identifiers: they end up in DB columns (255 chars),
# Qdrant payload filters and log lines.
_MAX_CLAIM_LEN = 128


async def get_db_session() -> AsyncGenerator[AsyncSession, None]:
    """Dependency for getting async database session."""
    async for session in get_async_session():
        yield session


def _unauthorized(detail: str) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=detail,
        headers={"WWW-Authenticate": "Bearer"},
    )


def _valid_claim(value: object) -> bool:
    return (
        isinstance(value, str)
        and 0 < len(value) <= _MAX_CLAIM_LEN
        and value.isprintable()
        and value.strip() == value
    )


async def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(security),
) -> dict:
    """Validate the bearer JWT and return ``{"user_id", "tenant_id"}``.

    Requires ``sub``, ``tenant_id`` and ``exp`` claims. Errors never echo token
    contents or library internals back to the caller.
    """
    if credentials is None or not credentials.credentials.strip():
        raise _unauthorized("Missing bearer token")

    token = credentials.credentials.strip()
    try:
        payload = jwt.decode(
            token,
            settings.jwt_secret,
            algorithms=[settings.jwt_algorithm],
            options={"require": ["exp", "sub"]},
        )
    except jwt.ExpiredSignatureError:
        raise _unauthorized("Token expired")
    except jwt.InvalidTokenError as e:
        logger.info("JWT validation failed", reason=type(e).__name__)
        raise _unauthorized("Invalid token")

    user_id = payload.get("sub")
    tenant_id = payload.get("tenant_id")
    if not _valid_claim(user_id) or not _valid_claim(tenant_id):
        raise _unauthorized("Invalid token claims")
    return {"user_id": user_id, "tenant_id": tenant_id}


def _load_public_key(path: str) -> ed25519.Ed25519PublicKey | None:
    key_path = Path(path)
    if not key_path.is_file():
        return None
    public_key = serialization.load_pem_public_key(key_path.read_bytes())
    return public_key if isinstance(public_key, ed25519.Ed25519PublicKey) else None


async def verify_agent_signature(
    signature: str, message: bytes, public_key_path: str | None = None
) -> bool:
    """Verify a base64 Ed25519 signature over ``message``.

    Fails closed: a missing or wrong key file means the signature is rejected
    (previously a missing key accepted every signature).
    """
    try:
        public_key = _load_public_key(public_key_path or settings.ed25519_public_key_path)
    except (OSError, ValueError) as e:
        logger.warning("Could not load agent public key", error=str(e))
        return False
    if public_key is None:
        logger.warning("Agent public key not configured; rejecting signed request")
        return False
    try:
        public_key.verify(base64.b64decode(signature, validate=True), message)
        return True
    except (InvalidSignature, binascii.Error, ValueError):
        return False
