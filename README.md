# LoopMind Memory (HSG v4) Backend

A memory service for AI agents: it ingests text, redacts PII, screens it for prompt
injection, stores it in Postgres, embeds it into Qdrant, links entities in Neo4j, and
answers hybrid (vector + graph + recency + trust) queries with an explanation of why each
memory was returned.

> **Status:** research prototype. The core ingest -> embed -> query path is covered by an
> offline test suite and was smoke-tested against PostgreSQL 16 and Redis 7. Many of the
> advanced modules (adapter training, NeuralGuard actions, webhooks, export) have no tests
> yet. Design targets in `docs/` (latency, competitor comparisons) are not measurements.

## What it does

- **Ingest** (`POST /v1/memories`): normalise text, strip invisible characters, redact
  emails / phone numbers / card numbers (Luhn-checked) / SSNs / IPs, scan for prompt
  injection (ANTIVIRAL: pass, low-trust or quarantine), classify into a sector (episodic,
  semantic, procedural, emotional, workspace), extract entities and triples, queue an
  embedding job.
- **Embedding worker** (`python -m workers.embedding_worker`): embeds chunks and upserts them
  into one Qdrant collection per sector, tagged with the tenant.
- **Query** (`POST /v1/query`, `/v1/query/context`): vector search filtered by tenant, optional
  1-2 hop graph expansion, hybrid scoring, and an LLM-ready context in which every memory is
  fenced as untrusted data.
- **Multi-tenant**: tenant and user come from the JWT; results are re-checked against the
  database so other tenants' and quarantined memories are never returned.

## Quick start

Requires Python 3.11+.

```bash
git clone https://github.com/krishnakm143/Loop_MInd-Memory.git
cd Loop_MInd-Memory
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

### 1. Run the tests (no services, no API keys)

```bash
pytest            # unit, API and end-to-end tests, all in-process
ruff check .
```

The test suite uses SQLite, fakeredis, Qdrant's embedded `:memory:` engine,
`GRAPH_BACKEND=none` and the local embedding model. Live-service smoke tests are skipped
unless you set `LOOPMIND_INTEGRATION=1` with real services running.

### 2. Explore the API without any services

```bash
DATABASE_URL=sqlite+aiosqlite:///./loopmind-dev.db \
QDRANT_URL=:memory: GRAPH_BACKEND=none ENABLE_DEV_AUTH=true \
uvicorn api.main:app --port 8000
```

Open http://localhost:8000/docs, call `POST /v1/auth/token` to get a token and click
**Authorize**. Ingest works in this mode, but nothing becomes searchable: without Redis no
embedding job is queued, and the in-process Qdrant is not shared with a worker. Use the
full stack below for real queries.

### 3. Full stack with Docker Compose

```bash
cp .env.example .env
# Set POSTGRES_PASSWORD, NEO4J_PASSWORD (8+ chars) and JWT_SECRET_KEY (32+ chars), e.g.
#   python -c "import secrets; print(secrets.token_urlsafe(48))"
docker compose up -d --build      # the api container runs `alembic upgrade head` first
curl http://localhost:8000/health
```

This starts Postgres 17, Redis 8.2, Qdrant 1.20, Neo4j 5.26, the API (port 8000, bound to
127.0.0.1) and the embedding worker. The token endpoint is off by default; mint a token with

```bash
JWT_SECRET_KEY=<same value as in .env> python scripts/generate_jwt_token.py --user-id alice --tenant-id acme
```

or set `ENABLE_DEV_AUTH=true` in `.env` for local development (it is refused when
`ENVIRONMENT=production`).

### 4. Run the API and worker on your machine against the Compose services

```bash
docker compose up -d postgres redis qdrant neo4j
set -a; . ./.env; set +a          # export the settings into this shell
alembic upgrade head              # uses DATABASE_URL
uvicorn api.main:app --reload     # API
python -m workers.embedding_worker   # worker, in a second terminal (export .env there too)
```

## Configuration

All settings come from environment variables (the app does not read `.env` by itself; see
`.env.example` for the full list). The important ones:

| Variable | Default | Notes |
| --- | --- | --- |
| `ENVIRONMENT` | `development` | `production` requires a 32+ char `JWT_SECRET_KEY` and `ENABLE_DEV_AUTH=false` |
| `DATABASE_URL` | local Postgres | `postgresql+asyncpg://...` or `sqlite+aiosqlite:///...` |
| `REDIS_URL` | `redis://localhost:6379/0` | embedding queue and caches |
| `QDRANT_URL` | `http://localhost:6333` | `:memory:` runs Qdrant in-process |
| `GRAPH_BACKEND` | `neo4j` | `none` disables graph features |
| `JWT_SECRET_KEY` | random per process | outside production only |
| `ENABLE_DEV_AUTH` | `false` | mounts `POST /v1/auth/token` (mints tokens for any tenant) |
| `EMBEDDING_MODEL` | `local` | `local` (hashing, offline, not semantic) or `openai` |
| `MAX_MEMORY_CHARS` | `50000` | plus `MAX_QUERY_CHARS`, `MAX_TAGS`, `MAX_METADATA_BYTES` |

The `local` embedding model is a deterministic feature-hashing model: free, fast and offline,
but it matches words rather than meaning. Use `EMBEDDING_MODEL=openai` with
`OPENAI_API_KEY` for semantic retrieval. Changing the model or `EMBEDDING_DIMENSION` needs a
re-embed (collections are created with a fixed size).

## Authentication

Every endpoint except `/`, `/health*` and `/v1/monitoring/*` (meant for probes and
scrapers; restrict them at the network level) needs `Authorization: Bearer <JWT>` signed
with `JWT_SECRET_KEY`. Tokens must carry `sub` (user), `tenant_id` and `exp`. The API does not
issue tokens in production; your identity provider or backend should mint them with the
shared secret.

## API overview

Full, current list: http://localhost:8000/docs. Main groups:

- `GET /health`, `/health/db`, `/health/redis`, `/health/qdrant`, `/health/neo4j`
- `POST /v1/memories`, `GET /v1/memories/{id}`
- `POST /v1/batch/memories`, `DELETE /v1/batch/memories`, `POST /v1/batch/queries`
- `POST /v1/query`, `POST /v1/query/simple`, `POST /v1/query/context`, `GET /v1/query/explain/{id}`
- `/v1/analytics/*`, `/v1/monitoring/*`, `/v1/history/*`, `/v1/export/*`, `/v1/webhooks/*`,
  `/v1/temporal/*`, `/v1/actions/*`, `/fast/*`

## Project layout

```
api/          FastAPI app, settings, routes
core/         SQLAlchemy models, DB session, Redis/Qdrant/Neo4j clients, job queue
services/     preprocessing, ANTIVIRAL, extraction, retrieval, context assembly, ...
workers/      embedding worker
dynamics/     decay, co-activation, GNN re-ranking
training/     adapter training pipeline (experimental, untested)
alembic/      database migrations
tests/        offline test suite
scripts/      manual scripts that talk to live services
docs/         build guide, design notes, data-flow diagram
```

## Development

```bash
pytest -q                 # offline suite; deprecation warnings are errors
ruff check .
pytest --cov              # coverage
```

CI (`.github/workflows/ci.yml`) runs ruff and the offline suite on Python 3.11-3.13.

## Architecture

See `docs/BUILD_GUIDE.md`, `docs/STORAGE_ARCHITECTURE.md`, `docs/PHASE2_EMBEDDING_WORKER.md`
and `docs/data-flow.svg`.

Client -> API -> Preprocessor (PII) -> ANTIVIRAL -> Sector classifier -> Postgres ->
Redis queue -> Embedding worker -> Qdrant; extraction -> Neo4j (HSG). Queries: embed ->
Qdrant (tenant-filtered) -> graph expansion -> hybrid scoring -> tenant/quarantine re-check
-> context assembly.

## License

No license has been chosen yet; ask the repository owner before reusing the code.
