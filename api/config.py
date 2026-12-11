"""Configuration management using pydantic-settings.

Settings are read from environment variables only. For local development load a
``.env`` file into the environment yourself, e.g. ``uvicorn api.main:app --env-file .env``
or ``set -a; source .env; set +a``. Nothing secret has a usable default.
"""

import secrets
import warnings
from functools import cached_property
from typing import Literal
from urllib.parse import quote

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        case_sensitive=False,
        extra="ignore",
        env_ignore_empty=True,  # "KEY=" in an env file means "use the default"
    )

    environment: Literal["development", "test", "production"] = Field(
        default="development", description="Deployment environment"
    )

    # Database
    database_url: str = Field(
        default="postgresql+asyncpg://postgres:postgres@localhost:5432/LoopMind_Memory",
        description="SQLAlchemy async database URL (asyncpg for Postgres, aiosqlite for tests)",
    )

    # Redis
    redis_url: str = Field(default="redis://localhost:6379/0", description="Redis connection URL")
    redis_host: str = Field(default="localhost", description="Redis host")
    redis_port: int = Field(default=6379, description="Redis port")
    redis_username: str | None = Field(default=None, description="Redis username (cloud Redis)")
    redis_password: SecretStr | None = Field(default=None, description="Redis password")

    # Qdrant (":memory:" runs the embedded in-process engine, handy for tests/demos)
    qdrant_url: str = Field(default="http://localhost:6333", description="Qdrant URL or :memory:")
    qdrant_api_key: SecretStr | None = Field(default=None, description="Qdrant API key")

    # Neo4j
    graph_backend: Literal["neo4j", "none"] = Field(
        default="neo4j", description="'none' disables the graph layer (vector-only retrieval)"
    )
    neo4j_uri: str = Field(default="bolt://localhost:7687", description="Neo4j connection URI")
    neo4j_user: str = Field(default="neo4j", description="Neo4j username")
    neo4j_password: SecretStr = Field(default=SecretStr(""), description="Neo4j password")

    # JWT Authentication
    jwt_secret_key: SecretStr | None = Field(
        default=None,
        description="HMAC secret for JWT signing. Required (>=32 chars) in production.",
    )
    jwt_algorithm: Literal["HS256", "HS384", "HS512"] = Field(default="HS256")
    jwt_access_token_expire_minutes: int = Field(default=30, ge=1, le=24 * 60)
    enable_dev_auth: bool = Field(
        default=False,
        description="Expose /v1/auth/token* endpoints that mint tokens for any user. Dev only.",
    )

    # Ed25519 Keys
    ed25519_private_key_path: str = Field(default="./keys/private_key.pem")
    ed25519_public_key_path: str = Field(default="./keys/public_key.pem")

    # API Configuration
    api_host: str = Field(default="127.0.0.1", description="API server host")
    api_port: int = Field(default=8000, description="API server port")
    api_reload: bool = Field(default=False, description="Enable auto-reload in development")
    api_log_level: str = Field(default="info", description="API log level")
    warmup_connections: bool = Field(
        default=True, description="Probe all backing services on startup"
    )
    auto_create_tables: bool = Field(
        default=True,
        description="create_all() on startup (dev/SQLite); set false when Alembic owns the schema",
    )

    # Input limits (defence against oversized payloads)
    max_memory_chars: int = Field(default=50_000, ge=1, description="Max memory content length")
    max_query_chars: int = Field(default=2_000, ge=1, description="Max query text length")
    max_tags: int = Field(default=32, ge=0)
    max_tag_chars: int = Field(default=64, ge=1)
    max_metadata_bytes: int = Field(default=16_384, ge=0, description="Max JSON size of metadata")

    # Feature Flags
    enable_antiviral: bool = Field(default=True, description="Enable ANTIVIRAL scanning")
    enable_neuralguard: bool = Field(default=True, description="Enable NeuralGuard")
    enable_adapter_training: bool = Field(default=False)

    # Embedding Configuration
    embedding_model: Literal["local", "openai", "azure", "gemini"] = Field(
        default="local",
        description="'local' = deterministic offline hashing embeddings; 'openai' needs a key",
    )
    embedding_dimension: int = Field(default=1536, ge=8, le=8192)
    embedding_batch_size: int = Field(default=32, ge=1, le=2048)
    embedding_timeout_seconds: float = Field(default=30.0, gt=0)

    # OpenAI
    openai_api_key: SecretStr | None = Field(default=None, description="OpenAI API key")
    openai_base_url: str = Field(default="https://api.openai.com/v1")
    openai_embedding_model: str = Field(default="text-embedding-3-small")

    # Azure / Gemini (not implemented yet; kept for configuration compatibility)
    azure_openai_endpoint: str | None = None
    azure_openai_api_key: SecretStr | None = None
    azure_embedding_deployment: str | None = None
    google_api_key: SecretStr | None = None

    # S3/Object Store
    s3_endpoint_url: str | None = None
    s3_access_key_id: str | None = None
    s3_secret_access_key: SecretStr | None = None
    s3_bucket_name: str = Field(default="loopmind-memory-audit")
    s3_region: str = Field(default="us-east-1")

    # Monitoring
    sentry_dsn: str | None = None
    prometheus_port: int = Field(default=9090)

    # Security
    allowed_origins: str = Field(
        default="http://localhost:3000,http://localhost:8000",
        description="Comma-separated list of allowed CORS origins",
    )

    # LangCache (managed semantic cache, optional `langcache` extra)
    enable_langcache: bool = Field(default=False)
    langcache_api_key: SecretStr | None = None
    langcache_server_url: str = Field(default="https://gcp-us-east4.langcache.redis.io")
    langcache_cache_id: str | None = None

    @model_validator(mode="after")
    def _check_secrets(self) -> "Settings":
        secret = self.jwt_secret_key.get_secret_value() if self.jwt_secret_key else ""
        if self.environment == "production":
            if len(secret) < 32:
                raise ValueError("JWT_SECRET_KEY must be set to >=32 characters in production")
            if self.enable_dev_auth:
                raise ValueError("ENABLE_DEV_AUTH must be false in production")
        elif not secret:
            # Per-process random secret: safe default, tokens die with the process.
            warnings.warn(
                "JWT_SECRET_KEY not set; using an ephemeral random secret",
                RuntimeWarning,
                stacklevel=2,
            )
            self.jwt_secret_key = SecretStr(secrets.token_urlsafe(48))
        return self

    @property
    def cors_origins(self) -> list[str]:
        return [o.strip() for o in self.allowed_origins.split(",") if o.strip()]

    @cached_property
    def redis_dsn(self) -> str:
        """Effective Redis URL (explicit credentials win over REDIS_URL)."""
        password = self.redis_password.get_secret_value() if self.redis_password else ""
        if password:
            user = quote(self.redis_username or "", safe="")
            return (
                f"redis://{user}:{quote(password, safe='')}@{self.redis_host}:{self.redis_port}/0"
            )
        return self.redis_url

    @property
    def jwt_secret(self) -> str:
        assert self.jwt_secret_key is not None  # set by validator
        return self.jwt_secret_key.get_secret_value()


# Global settings instance
settings = Settings()
