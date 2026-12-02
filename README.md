# ForgePath Backend

Private, user-scoped backend services for ForgePath, an AI-assisted software engineering application. The API accepts bounded browser-uploaded source snapshots, performs codebase analysis, preserves review and approval state, and keeps consequential actions behind explicit user decisions.

Built with FastAPI, SQLAlchemy, PostgreSQL, Alembic, SQLite, Chroma, and LangGraph.

## What is implemented

- Account registration, login, refresh-session rotation/revocation, profile updates, email verification, and password reset.
- User-owned projects and immutable private source snapshots.
- Persistent owned-project listing supports reopening prior sessions without exposing another user's projects.
- Initial codebase reviews with durable job state, leases, retry handling, and AI-usage tracking.
- File investigation, code search, reference-integrity checks, and context-aware reports.
- Opt-in semantic indexing with snapshot-pinned vector namespaces.
- Snapshot-pinned project conversations with deterministic structural fallback, optional authorized semantic retrieval, and source-verified evidence.
- Review findings promoted into explicit tasks.
- Task planning, patch generation, proposal approval/rejection, and verified `.diff` export.
- Explicitly confirmed browser-local patch application with full-snapshot and file-hash validation.
- Detection of approved patches when their exact proposed content appears in a later upload.
- Legacy administrator-mapped local workspace APIs for planning, patching, rollback, and tests.
- Platform-managed NVIDIA Nemotron plus encrypted per-user NVIDIA, OpenAI, Anthropic, and Hugging Face credentials.

AI-backed operations may incur provider charges and should be initiated deliberately.

## Architecture

```text
React client
    |
    v
FastAPI
    +-- PostgreSQL: users, projects, reviews, tasks, settings, usage, workflows
    +-- Private filesystem: immutable user/project/snapshot source trees
    +-- SQLite: owner-scoped local instructions and project conversations
    +-- Chroma: optional snapshot-scoped semantic indexes
    +-- AI providers: platform configuration or encrypted per-user credentials
```

PostgreSQL is the source of truth for durable application state. Source snapshots are stored outside PostgreSQL in an operator-selected private directory. Enabled SQLite and Chroma data must also be included in the deployment backup strategy.

## Requirements

- Python 3.13 recommended (the container image uses Python 3.13).
- PostgreSQL 16 recommended.
- Docker with Compose, or an independently managed PostgreSQL instance.
- A Brevo API key and verified sender for verification/reset emails.
- The sibling `ForgePath--Frontend` repository for the browser application.

## Local setup

### 1. Create and activate a virtual environment

PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -B -m pip install --upgrade pip
python -B -m pip install -r requirements.txt
```

Direct production dependencies are pinned to the versions verified by the
backend test suite so local and container installs do not silently drift.

The production requirements do not include pytest. Install it explicitly in development environments that run the test suite:

```powershell
python -B -m pip install pytest
```

POSIX:

```bash
python -m venv .venv
source .venv/bin/activate
python -B -m pip install --upgrade pip
python -B -m pip install -r requirements.txt
```

### 2. Configure the environment

Create `.env`, replace every placeholder, and never commit it. The same file is
used by local Python commands and by Docker Compose.

```dotenv
POSTGRES_DB=forgepath
POSTGRES_USER=forgepath_user
POSTGRES_PASSWORD=<strong-random-url-safe-password>

DATABASE_URL=postgresql+asyncpg://forgepath_user:<same-password>@localhost:5433/forgepath

JWT_SECRET_KEY=<at-least-32-random-characters>
PASSWORD_RESET_SECRET_KEY=<independent-random-secret-at-least-32-characters>

BREVO_API_KEY=<brevo-api-key>
BREVO_SENDER_EMAIL=<verified-sender@example.com>
BREVO_SENDER_NAME=ForgePath

CORS_ORIGINS=https://localhost:5173
TRUSTED_HOSTS=localhost,127.0.0.1,backend
REFRESH_COOKIE_SECURE=false

PROJECT_SNAPSHOT_DIRECTORY=<absolute-private-directory-for-local-python>
AI_CREDENTIALS_ENCRYPTION_KEY=<fernet-key>
```

Use `REFRESH_COOKIE_SECURE=false` only for the loopback HTTP Docker frontend.
Keep it `true` behind production HTTPS. Compose replaces `DATABASE_URL`, snapshot
storage, conversation storage, and the XDG data directory with container-private
values; local Python continues using the values above.

Generate independent secrets locally:

```powershell
python -B -c "import secrets; print(secrets.token_urlsafe(48))"
python -B -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
```

### 3. Start with Docker Compose

Validate interpolation before creating containers:

```powershell
docker compose config --quiet
```

Start PostgreSQL, apply Alembic explicitly, and then start the application:

```powershell
docker compose build backend frontend
docker compose up -d db
docker compose run --rm migrate
docker compose up -d
docker compose ps
```

Compose never applies migrations during backend startup. PostgreSQL, FastAPI, and
the frontend bind to `127.0.0.1` by default. The frontend is available at
`http://127.0.0.1:5173`; it proxies `/api` internally to FastAPI. Private snapshots,
conversation history, semantic vectors, and job receipts persist in the
`forgepath_private_data` volume.

pgAdmin is optional and does not start normally. Set a strong `PGADMIN_PASSWORD`
in `.env`, then start it only when needed:

```powershell
docker compose --profile tools up -d pgadmin
```

Stop the stack without deleting its named volumes:

```powershell
docker compose down
```

### 4. Local Python development

To run FastAPI outside Docker, start only PostgreSQL and use the activated Python
environment:

```powershell
docker compose up -d db
python -B -m alembic heads
python -B -m alembic upgrade head
python -B -m alembic current
python -B -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

There should be exactly one Alembic head. Apply migrations before starting code
that depends on a new schema revision.

- API root: `http://127.0.0.1:8000/`
- OpenAPI UI: `http://127.0.0.1:8000/docs`
- Health: `http://127.0.0.1:8000/health`
- Database health: `http://127.0.0.1:8000/health/db`

## Configuration reference

| Variable | Required | Purpose |
| --- | --- | --- |
| `DATABASE_URL` | Yes | Async SQLAlchemy PostgreSQL URL. |
| `JWT_SECRET_KEY` | Yes | Access-token signing key; minimum 32 characters. |
| `JWT_ALGORITHM` | No | JWT algorithm; currently restricted to `HS256`. |
| `ACCESS_TOKEN_EXPIRE_MINUTES` | No | Access-token lifetime; default `30`. |
| `REFRESH_TOKEN_EXPIRE_DAYS` | No | Refresh-token lifetime; default `7`. |
| `REFRESH_COOKIE_SECURE` | No | Require HTTPS refresh cookies; defaults to `true`. |
| `CORS_ORIGINS` | No | Comma-separated allowed frontend origins. |
| `TRUSTED_HOSTS` | No | Comma-separated HTTP Host allowlist. Configure the public API hostname in production. |
| `BREVO_API_KEY` | Yes | Transactional email credential. |
| `BREVO_SENDER_EMAIL` | Yes | Verified sender address. |
| `BREVO_SENDER_NAME` | No | Sender display name. |
| `PASSWORD_RESET_SECRET_KEY` | Yes | Independent password-reset signing secret; minimum 32 characters. |
| `PROJECT_SNAPSHOT_DIRECTORY` | For uploads | Absolute private directory for immutable snapshots. |
| `AI_CREDENTIALS_ENCRYPTION_KEY` | For personal providers | Fernet key used to encrypt user API keys. |
| `NVIDIA_API_KEY` | For platform AI | One server-only credential for Nemotron 3 Ultra completions and NVIDIA semantic embeddings. |
| `EMBEDDING_PROVIDER` | No | Set to `nvidia` to enable semantic indexing. The old `openai` value starts with indexing disabled until changed. |
| `EMBEDDING_MODEL` | No | Defaults to `nvidia/nemotron-3.5-embed-1b`. |
| `EMBEDDING_DIMENSIONS` | No | Defaults to `2048`; NVIDIA supports `128–2048`. |
| `EMBEDDING_BATCH_SIZE` | No | Embedding batch size, `1–128`. |
| `FORGEPATH_CONVERSATION_DB` | No | Absolute SQLite path for project conversations. |
| `FORGEPATH_INVESTIGATION_REQUIRE_BYOK` | No | Require a saved personal provider before persistent investigation calls; defaults to `false`. |
| `FORGEPATH_ALLOW_DIRECT_PROJECT_TESTS` | No | Trusted local-development opt-in for synchronous tests; defaults to `false`. Prefer the Test Lab worker. |
| `WORKSPACE_ALLOWED_ROOTS` | For legacy APIs | Semicolon-separated server-local roots. |
| `WORKSPACE_ROOT_OWNERS` | For legacy APIs | JSON mapping of exact roots to owner UUIDs. |

### Storage permissions

`PROJECT_SNAPSHOT_DIRECTORY` must be absolute, private to the backend service account, and not a symlink or junction. On POSIX systems ForgePath rejects snapshot roots accessible by group or other users.

The conversation SQLite database contains questions, reports, and verified source quotations in plaintext. Restrict its permissions and back it up only when history must be retained.

Legacy local-instruction SQLite files are stored in per-user directories when an authenticated workspace scope is active. Investigation conversations share one configured SQLite file but every operation is constrained by both owner and project identifiers.

## Primary API areas

All application endpoints are under `/api/v1`.

| Area | Prefix | Notes |
| --- | --- | --- |
| Authentication | `/auth` | Signup, login, refresh, logout, profile update, verification, reset. |
| Projects | `/projects` | User-owned lifecycle and deletion. |
| Snapshots | `/projects/{id}/snapshot` | Bounded browser source upload and metadata. |
| Reviews | `/projects/{id}/reviews` | Initial review jobs and results. |
| Tasks | `/projects/{id}/tasks` | Findings, plans, patches, decisions, exports. |
| Investigation | `/projects/{id}/investigation*` | Snapshot file and context-aware analysis. |
| Conversations | `/projects/{id}/investigation/conversations` | Persistent snapshot-pinned questions; preview is free and AI/embedding calls require explicit confirmation. |
| Semantic index | `/projects/{id}/semantic-index*` | Estimate, build, status, search, removal. |
| AI configuration | `/ai/configuration` | Encrypted per-user provider settings. |
| AI usage | `/ai/usage` | User-scoped usage and test metrics. |
| Legacy workspace | `/workspace`, `/task-planning`, `/code-patch` | Administrator-mapped local workflows. |
| Agent orchestration | `/agent/workflows` | Approval-gated local workflow state. |

Use `/docs` as the generated request/response reference for the running revision.

## Browser-project workflow

```text
Select folder
  -> preview permitted files
  -> upload immutable snapshot
  -> initial review
  -> save finding as task
  -> approve and create plan
  -> create patch proposal
  -> approve or reject proposal
  -> explicitly confirm local application
  -> verify the connected folder and exact source hash
  -> replace one existing file in the browser
  -> upload the updated immutable snapshot
  -> reconcile the exact proposal as applied
```

Approval of a plan or patch never edits a file by itself. Local application requires a separate confirmation and browser write permission. Browser-uploaded projects are not arbitrary server filesystem paths, and the backend never receives a client filesystem path.

## Security boundaries

- Every project, review, task, snapshot, conversation, and semantic namespace is user-scoped.
- Sign-out revokes the hashed refresh-session record and removes the HTTP-only refresh cookie.
- Snapshot paths are relative, bounded, extension-checked, and screened for sensitive filenames and credential-like content.
- Snapshots are immutable and checksum-verified when read.
- Plans, patches, decisions, and exports are pinned to exact snapshots and hashes.
- Local patch application reauthorizes the approved proposal immediately before the browser write and binds the replacement upload to its expected base snapshot.
- Duplicate paid planning/patch calls are fenced with durable tokens and timeouts.
- Personal provider keys are encrypted with Fernet and never serialized in API responses.
- Legacy workspace APIs require both an allowlisted root and explicit root-to-user ownership.
- Patch application, rollback, test execution, connection tests, and other consequential actions require explicit authorization.
- Do not expose PostgreSQL, pgAdmin, snapshot storage, Chroma, SQLite, or development servers to untrusted networks.

## Isolated test execution

### Persistent initial-review worker

Initial snapshot reviews are queued in PostgreSQL and claimed by a separate
worker. Compose starts `review-worker` with the normal application stack. For
local Python development, keep this command running in a separate activated
backend terminal:

```powershell
python -B -m app.services.project_review_worker
```

The worker revalidates the active snapshot before its first provider call.
Expired queued claims are safe to reclaim because no provider call has begun;
expired running reviews are marked interrupted and are never retried without a
new explicit request.

### Persistent Test Lab worker

The `project_test_jobs` table stores explicit approvals pinned to the owner,
project, snapshot ID/hash, runner and timeout. Migration `6f17a8c2d904` adds
worker leases, cancellation requests and bounded output to the stage 1 table.
It preserves existing jobs and execution history. Review the migration and run
`python -B -m alembic upgrade head` before starting a worker; do not start a
worker against the old schema. Previously queued stage 1 preview approvals are
retained as `stale` and require a fresh approval before execution.

- `POST /api/v1/projects/{id}/tests/jobs`: queue an approval with a caller-generated
  UUID `request_id`, `expected_snapshot_id`, `runner`, `timeout_seconds`, and
  `approval: "run"`. Reuse the same request ID when retrying an uncertain response.
- `GET /api/v1/projects/{id}/tests/jobs`: owned history, with `limit` (1–100) and `offset`.
- `GET /api/v1/projects/{id}/tests/jobs/{job_id}`: owned status.
- `GET /api/v1/projects/{id}/tests/worker-status` returns worker availability and the most recent heartbeat to the authenticated project owner. The worker writes a heartbeat every five seconds, including while executing a job. A heartbeat expires after 20 seconds. Before the first report, availability is unknown.
- `POST /api/v1/projects/{id}/tests/jobs/{job_id}/cancel`: cancel a queued job or
  request termination of a running sandbox. A running job stays `running` until
  the worker confirms sandbox cleanup and saves its terminal state.

Only one queued/running job may exist per project. A new submission for a newer
snapshot marks an older queued approval stale. Replaying a request returns its
saved state; it never restarts a cancelled job. The worker checks the owner,
active snapshot ID/hash and source integrity before executing. It keeps a
30-second renewable lease, stores at most 64 KiB per output stream, and marks
abandoned runs as errors only after verifying container removal. Retrying an
abandoned job requires a new explicit approval.

TL01 migration `c6a802bd9471` seeds one shared worker slot. Claims lock this row until the capacity check and job transition commit. Queued jobs may wait longer than the execution timeout. The API reports queue wait separately from the runner's measured duration. An expired lease waits for recovery. If cleanup is blocked, restore the worker's access to the same Docker engine and allow recovery to verify removal. Keep old workers stopped when deploying the new claim protocol.

Run focused checks in the activated backend environment:

```powershell
python -B scripts/check_workspace_security.py
python -B -m pytest -q -p no:cacheprovider tests/test_project_test_jobs.py
python -B -m pytest -q -p no:cacheprovider tests/test_project_test_worker.py tests/test_sandbox_execution.py
```

With the dedicated disposable PostgreSQL fixture configured as described below:

```powershell
python -B -m pytest -q -p no:cacheprovider tests/test_postgres_integration.py -k "project_test_jobs or project_test_worker"
```

That opt-in integration fixture applies migrations only to its validated test
database. For the application database, run `python -B -m alembic upgrade head`
yourself only after reviewing the migration and verification results.

### Worker deployment and execution adapter

Build the sandbox images below first. For local Python development, run the API
and this worker in separate terminals with the same database and
`PROJECT_SNAPSHOT_DIRECTORY` configuration:

```powershell
python -B -m app.services.test_execution.worker
```

For Compose, the worker is an **opt-in profile**. It reads the same private
snapshot volume as the API, streams only verified files to the sandbox over
stdin, and does not mount that volume in a sandbox container. Use this profile
only when the API also runs in Compose; a locally run API uses a different
snapshot directory and needs the local Python worker above:

```powershell
docker compose build test-worker
docker compose --profile test-worker up -d test-worker
docker compose ps test-worker
```

The worker alone receives the Docker socket; the API container never does.
The worker receives only its database connection and inert placeholders for
unrelated application settings, not provider credentials.
Docker socket access grants powerful control of the host. Run this profile only
on a trusted local machine or a dedicated sandbox host. For Linux engines whose
socket group is not 0, set `DOCKER_SOCKET_GID` to the numeric socket group before
starting the worker. Production deployment needs a dedicated Docker engine and
operational isolation appropriate to that host. The older synchronous endpoint
still requires a locally run FastAPI process with Docker; the Test Lab UI now
defaults to the persistent worker queue.

ForgePath supports authorized test execution against saved,
user-owned project snapshots using isolated Docker containers.

Supported runners:

- Python — pytest
- JavaScript — npm test
- Go — go test ./...

Build the sandbox images:

```powershell
docker build -f sandbox/Dockerfile.pytest -t forgepath-pytest-sandbox:dev sandbox
docker build -f sandbox/Dockerfile.npm -t forgepath-npm-sandbox:dev sandbox
docker build -f sandbox/Dockerfile.go -t forgepath-go-sandbox:dev sandbox
```

With those images built and Docker accessible from the activated backend
terminal, the real streamed-worker smoke test is opt-in:

```powershell
$env:FORGEPATH_DOCKER_TESTS = "1"
python -B -m pytest -q -p no:cacheprovider tests/test_project_test_execution.py -k "real_worker_streams or real_worker_cancels"
Remove-Item Env:FORGEPATH_DOCKER_TESTS
```

Security features:

- Explicit execution authorization.
- Account and project isolation.
- Disabled container networking.
- Non-root execution.
- Resource and execution time limits.
- Automatic container cleanup.
- No fallback to host execution.

External dependency
provisioning is not yet supported.

## Tests and verification

Run the isolated security/regression suite without loading `.env`, contacting providers, or executing subprocesses:

```powershell
python -B scripts/check_workspace_security.py
```

This suite creates temporary SQLite databases and verifies owner isolation, WAL persistence, integrity checks, conversation deletion boundaries, and legacy instruction separation. It never uses a production SQLite file.

Run the complete suite when the test environment is configured:

```powershell
python -B -m pytest -q
```

Profile persistence also has an opt-in PostgreSQL integration test. It requires the dedicated disposable database identity enforced by `tests/test_postgres_integration.py`; the test refuses any other host, database, or user and applies migrations only to that test database. Ports `5545` and `5546` are reserved for this fixture so it does not overlap the existing M10 development container on port `5544`.

```powershell
docker run --name forgepath-profile-test-db --rm -d -p 127.0.0.1:5545:5432 -e POSTGRES_DB=forgepath_m10 -e POSTGRES_USER=forgepath_test -e POSTGRES_PASSWORD=forgepath_test postgres:16-alpine
docker exec forgepath-profile-test-db pg_isready -U forgepath_test -d forgepath_m10
$env:FORGEPATH_M10_TEST_DATABASE_URL = "postgresql+asyncpg://forgepath_test:forgepath_test@127.0.0.1:5545/forgepath_m10"
python -B -m pytest -q -p no:cacheprovider tests/test_postgres_integration.py -k profile_update
Remove-Item Env:FORGEPATH_M10_TEST_DATABASE_URL
docker stop forgepath-profile-test-db
```

Read-only migration checks:

```powershell
python -B -m alembic heads
python -B -m alembic current
```

The isolated runner supplies test-only settings, blocks network/process access, and disables automatic third-party pytest plugin loading.

## Repository layout

```text
app/
  api/                 FastAPI routers and dependencies
  core/                settings, auth, provider and request contexts
  db/                  SQLAlchemy engine and declarative base
  models/              PostgreSQL ORM models
  schemas/             validated API/service contracts
  services/            snapshots, reviews, indexing, planning, patches, agents
alembic/versions/       ordered PostgreSQL migrations
scripts/                isolated checks and maintenance helpers
tests/                  unit, route, security, and workflow regressions
```

## Troubleshooting

### Import fails before the server starts

Settings are validated at import time. Confirm the database URL, JWT/reset secrets, and Brevo values are present. Do not weaken validation or place real credentials in source control.

### Login works, but refresh fails locally

For trusted HTTP development, set `REFRESH_COOKIE_SECURE=false`. Restore secure cookies before HTTPS deployment.

### Snapshot upload returns 503

Confirm `PROJECT_SNAPSHOT_DIRECTORY` is absolute, writable by the service account, not a link/junction, and privately permissioned.

### Semantic indexing returns 503

Indexing is optional. Set `EMBEDDING_PROVIDER=nvidia`, `EMBEDDING_MODEL=nvidia/nemotron-3.5-embed-1b`, and `EMBEDDING_DIMENSIONS=2048`, and provide the server-only `NVIDIA_API_KEY`. Restart after changing these values. If the previous OpenAI model or dimensions remain explicitly configured, replace those values as well. Existing incompatible collections are preserved and require an explicitly confirmed re-index.

### Personal AI settings return 503

Set a valid Fernet `AI_CREDENTIALS_ENCRYPTION_KEY`. Existing ciphertext requires the same key.

### A task becomes historical after upload

Tasks are pinned to their source snapshot. Create new work from the current review. Approved proposals whose exact content appears in a new snapshot are marked applied.

## Operational notes

- Back up PostgreSQL and any enabled snapshot, SQLite, and Chroma storage.
- Apply migrations once per deployment before starting the new revision.
- The included frontend nginx container supplies SPA fallback, bounded uploads, long API timeouts, and baseline security headers. Terminate production TLS at a trusted reverse proxy and keep refresh cookies secure.
- Compose services bind to loopback by default. Set an explicit bind address only behind a firewall or reverse proxy.
- Coordinate local Chroma access; multi-worker indexing needs a durable distributed lock/job queue.

## Related repository

The React client lives in `ForgePath--Frontend`. Its Vite server proxies `/api` to `http://127.0.0.1:8000` by default.
