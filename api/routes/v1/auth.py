"""Development-only token minting endpoints.

These endpoints issue a JWT for *any* user/tenant, so they are only mounted when
``ENABLE_DEV_AUTH=true`` (never allowed in production). Real deployments should
use their identity provider to mint tokens signed with ``JWT_SECRET_KEY``.
"""

from datetime import datetime, timedelta, timezone

import jwt
from fastapi import APIRouter
from pydantic import BaseModel, Field

from api.config import settings

router = APIRouter(prefix="/v1/auth", tags=["auth (development only)"])

_ID_PATTERN = r"^[A-Za-z0-9_.@:-]{1,128}$"


class TokenRequest(BaseModel):
    """Request model for token generation."""

    user_id: str = Field(default="test_user", pattern=_ID_PATTERN)
    tenant_id: str = Field(default="default_tenant", pattern=_ID_PATTERN)


class TokenResponse(BaseModel):
    """Response model for token generation."""

    access_token: str
    token_type: str = "bearer"
    expires_in: int
    user_id: str
    tenant_id: str


def create_access_token(user_id: str, tenant_id: str, expires_minutes: int | None = None) -> str:
    """Sign a JWT with the configured secret (also used by scripts and tests)."""
    now = datetime.now(timezone.utc)
    minutes = expires_minutes or settings.jwt_access_token_expire_minutes
    payload = {
        "sub": user_id,
        "tenant_id": tenant_id,
        "iat": now,
        "exp": now + timedelta(minutes=minutes),
    }
    return jwt.encode(payload, settings.jwt_secret, algorithm=settings.jwt_algorithm)


@router.post("/token", response_model=TokenResponse)
async def generate_token(request: TokenRequest) -> TokenResponse:
    """Mint a JWT for local testing (Swagger "Authorize" button, curl, SDK)."""
    return TokenResponse(
        access_token=create_access_token(request.user_id, request.tenant_id),
        expires_in=settings.jwt_access_token_expire_minutes * 60,
        user_id=request.user_id,
        tenant_id=request.tenant_id,
    )


@router.get("/token/quick", response_model=TokenResponse)
async def generate_quick_token() -> TokenResponse:
    """Mint a token for ``test_user`` / ``default_tenant``."""
    return await generate_token(TokenRequest())
