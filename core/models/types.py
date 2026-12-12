"""Portable column types.

Postgres keeps its native ``UUID``/``JSONB`` types (same DDL as the Alembic
migrations); other dialects (SQLite in the offline test suite) fall back to the
generic ``Uuid``/``JSON`` implementations.
"""

from sqlalchemy import JSON
from sqlalchemy import Uuid as UUID
from sqlalchemy.dialects import postgresql

JSONB = JSON().with_variant(postgresql.JSONB(), "postgresql")

__all__ = ["JSONB", "UUID"]
