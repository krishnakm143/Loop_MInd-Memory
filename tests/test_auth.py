"""JWT handling: missing, expired, tampered, wrong-algorithm and malformed tokens."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import jwt
import pytest

from api.config import settings

PROTECTED = "/v1/memories/00000000-0000-0000-0000-000000000000"


def _encode(payload: dict, key: str | None = None, alg: str = "HS256") -> str:
    return jwt.encode(payload, key or settings.jwt_secret, algorithm=alg)


def _claims(**overrides) -> dict:
    now = datetime.now(timezone.utc)
    claims = {"sub": "alice", "tenant_id": "tenant-a", "iat": now, "exp": now + timedelta(minutes=5)}
    claims.update(overrides)
    return {k: v for k, v in claims.items() if v is not None}


async def test_valid_token_reaches_handler(client, auth_headers):
    r = await client.get(PROTECTED, headers=auth_headers)
    assert r.status_code == 404  # authenticated; memory simply doesn't exist


async def test_missing_token(client):
    r = await client.get(PROTECTED)
    assert r.status_code == 401


@pytest.mark.parametrize(
    "header",
    ["Bearer", "Bearer ", "Basic abc", "Bearer not.a.jwt", "Bearer " + "a" * 5000],
)
async def test_malformed_authorization_header(client, header):
    r = await client.get(PROTECTED, headers={"Authorization": header})
    assert r.status_code in (401, 403)


async def test_expired_token(client):
    past = datetime.now(timezone.utc) - timedelta(hours=1)
    token = _encode(_claims(iat=past - timedelta(minutes=5), exp=past))
    r = await client.get(PROTECTED, headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 401
    assert r.json()["detail"] == "Token expired"


async def test_wrong_secret(client):
    token = _encode(_claims(), key="some-other-secret-that-is-also-long-enough-123")
    r = await client.get(PROTECTED, headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 401


async def test_alg_none_rejected(client):
    token = jwt.encode(_claims(), key=None, algorithm="none")
    r = await client.get(PROTECTED, headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 401


async def test_tampered_payload_rejected(client, make_token):
    header, _payload, sig = make_token().split(".")
    forged = jwt.utils.base64url_encode(b'{"sub":"alice","tenant_id":"tenant-b","exp":9999999999}')
    r = await client.get(
        PROTECTED, headers={"Authorization": f"Bearer {header}.{forged.decode()}.{sig}"}
    )
    assert r.status_code == 401


@pytest.mark.parametrize(
    "overrides",
    [
        {"tenant_id": None},
        {"sub": None},
        {"exp": None},
        {"tenant_id": ""},
        {"tenant_id": 123},
        {"tenant_id": " padded "},
        {"sub": "x" * 500},
        {"sub": "evil\nlog-line"},
    ],
)
async def test_bad_claims_rejected(client, overrides):
    token = _encode(_claims(**overrides))
    r = await client.get(PROTECTED, headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 401


async def test_error_detail_does_not_leak_internals(client):
    r = await client.get(PROTECTED, headers={"Authorization": "Bearer abc.def.ghi"})
    assert r.status_code == 401
    assert r.json()["detail"] in {"Invalid token", "Invalid token claims"}


async def test_dev_token_endpoint_issues_working_token(client):
    r = await client.post("/v1/auth/token", json={"user_id": "bob", "tenant_id": "t1"})
    assert r.status_code == 200
    token = r.json()["access_token"]
    r = await client.get(PROTECTED, headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 404


@pytest.mark.parametrize(
    "body",
    [
        {"user_id": "", "tenant_id": "t"},
        {"user_id": 5, "tenant_id": "t"},
        {"user_id": "bob space", "tenant_id": "t"},
        {"user_id": "bob", "tenant_id": "t\n"},
        {"user_id": "b" * 200, "tenant_id": "t"},
    ],
)
async def test_dev_token_endpoint_validates_input(client, body):
    r = await client.post("/v1/auth/token", json=body)
    assert r.status_code == 422


def test_production_requires_strong_secret(monkeypatch):
    from pydantic import ValidationError

    from api.config import Settings

    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("ENABLE_DEV_AUTH", "false")
    monkeypatch.setenv("JWT_SECRET_KEY", "short")
    with pytest.raises(ValidationError):
        Settings()

    monkeypatch.setenv("JWT_SECRET_KEY", "x" * 40)
    monkeypatch.setenv("ENABLE_DEV_AUTH", "true")
    with pytest.raises(ValidationError):
        Settings()

    monkeypatch.setenv("ENABLE_DEV_AUTH", "false")
    assert Settings().environment == "production"


@pytest.mark.filterwarnings("ignore:JWT_SECRET_KEY not set")
def test_missing_secret_outside_production_is_random(monkeypatch):
    from api.config import Settings

    monkeypatch.delenv("JWT_SECRET_KEY", raising=False)
    a, b = Settings(), Settings()
    assert a.jwt_secret != b.jwt_secret
    assert len(a.jwt_secret) >= 32
