# ForgePath backend

![ForgePath backend banner](docs/images/forgepath-banner.png)

[![Python](https://img.shields.io/badge/Python-3.13-3776AB)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)](https://fastapi.tiangolo.com/)
[![PostgreSQL](https://img.shields.io/badge/Database-PostgreSQL-4169E1)](https://www.postgresql.org/)
[![Docker](https://img.shields.io/badge/Sandbox-Docker-2496ED)](https://www.docker.com/)

[Live application](https://forgepath-frontend.vercel.app) · [Swagger API](https://forgepath-backend.onrender.com/docs) · [Frontend repository](https://github.com/Avi-0009/ForgePath--Frontend) · [Beta release notes](docs/releases/v0.1.0-beta.md)

ForgePath turns a local folder into a versioned engineering workspace. The API accepts an owned snapshot, records review findings and tracks a proposed fix from planning through sandbox tests and human approval. The browser holds permission to the original folder. Uploaded project IDs identify database records and private snapshots.

The private hosted deployment runs the API and review worker on Render, stores uploaded snapshots and job evidence in Neon PostgreSQL, and serves the frontend on Vercel. A dedicated Azure worker runs hosted pytest jobs in an isolated Docker sandbox during operator-controlled windows. The verified Stockroom workflow covered the saved baseline, exact candidate, test-bound approval, browser-local patch application, snapshot synchronization and final pytest run.

Set `PROJECT_REVIEW_SUBMISSIONS_ENABLED=false` and `PROJECT_TEST_SUBMISSIONS_ENABLED=false` on deployments without their respective workers. Disabled submissions return HTTP 503 for new jobs. Existing history remains available. Keep `FORGEPATH_ALLOW_DIRECT_PROJECT_TESTS=false` on the hosted API.

Hosted Test Lab requires the private access allowlist and `PROJECT_TEST_ALLOWED_RUNNERS=["pytest"]`. Bring up the worker and confirm its heartbeat before opening submissions. To close a window, pause submissions, verify the queue is drained and cleanup is complete, then stop the worker. The operator can deallocate the Azure VM once the worker is idle.

Investigation history defaults to SQLite for local development. The hosted Render deployment currently uses that filesystem-backed store, and a live probe confirmed loss across a redeploy. The PostgreSQL conversation backend can be selected after the history migration and a reviewed cutover. Snapshots and test evidence already persist independently in PostgreSQL.

## Architecture

```mermaid
flowchart LR
  Browser -->|snapshot and decisions| API[FastAPI]
  API --> PG[(PostgreSQL)]
  API --> Files[Private snapshot storage]
  API --> Context[(SQLite context and conversations)]
  API --> Vectors[(Chroma semantic indexes)]
  Review[Review worker] --> PG
  Review --> Files
  Review --> AI[Configured AI provider]
  API --> AI
  Tests[Test worker] --> PG
  Tests --> Files
  Tests --> Docker[Isolated test container]
  Browser -->|approved local write| Folder[Selected folder]
```

| Location | Responsibility |
|---|---|
| `app/api/v1/routes/` | Authentication, projects, investigations, review tasks, approvals, execution and job history |
| `app/models/`, `app/schemas/`, `app/db/` | SQLAlchemy records, validated contracts and async database sessions |
| `app/services/` | Snapshot publication, source retrieval, semantic indexing, conversations, planning and patch verification |
| `app/services/test_execution/` | Candidate identity, execution, evidence, baseline comparison, repair and recovery |
| `app/core/` | Configuration, security primitives and provider adapters |
| `alembic/versions/`, `sandbox/`, `tests/` | Database evolution, runner images and regression coverage |

### From review to application

1. Ingest eligible files into an owner-scoped snapshot. The manifest records identity, checksums and inventory. Reconnecting a folder requires verifying the selected local contents.
2. A review worker processes the initial review. Investigation supports source-backed conversation, lexical retrieval and optional explicitly authorized semantic indexing. A user can turn a saved review finding into a task and approve planning and patch generation.
3. Test Lab can execute the saved snapshot or overlay a single proposed file in a disposable copy. Job evidence binds to the project, snapshot and candidate hashes. A baseline comparison and structured failures help explain what changed.
4. Failure investigation and repair generation require explicit user actions. A generated repair has its own revision and evidence checks. Overlapping paid Test Lab operations are coordinated across PostgreSQL processes. A provider disconnect can still leave the billing outcome uncertain.
5. Approval records the decision. Browser-local application separately verifies folder and file identity, writes the authorized change, reads it back and synchronizes a new snapshot. Historical records retain their original identities.

Legacy allowlisted server workspaces and LangGraph thread history use separate contracts. Their paths and thread IDs are distinct from uploaded projects and review tasks.

## Windows development

Use Python 3.13, Docker Desktop with Linux containers, and the sibling frontend checkout. From this repository, create the environment once:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -B -m pip install -r requirements.txt
```

Supply configuration locally. Keep the same database and private snapshot directory for the API and workers. Use independent secrets for access tokens and password reset. Store encryption keys outside Git.

| Environment | Value or purpose |
|---|---|
| `DATABASE_URL` | `postgresql+asyncpg://<user>:<url-encoded-password>@127.0.0.1:5433/<database>` |
| `POSTGRES_DB`, `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_PORT` | Compose database name, role, password and published port. Match the local API URL. |
| `PROJECT_SNAPSHOT_DIRECTORY` | Absolute private path such as `C:\ForgePathData\snapshots`. Keep it outside uploaded folders. |
| `FORGEPATH_CONVERSATION_DB` | Optional private SQLite conversation database path |
| `PROJECT_CONVERSATION_BACKEND` | `sqlite` by default. Select `postgresql` after applying migration `8c74f20a1d93` and reviewing existing SQLite history. |
| `JWT_SECRET_KEY`, `PASSWORD_RESET_SECRET_KEY` | Independent server secrets of at least 32 characters each |
| `JWT_ALGORITHM`, `ACCESS_TOKEN_EXPIRE_MINUTES`, `REFRESH_TOKEN_EXPIRE_DAYS` | HS256 and session lifetimes |
| `CORS_ORIGINS`, `TRUSTED_HOSTS`, `REFRESH_COOKIE_SECURE` | Allowed browser origins, host names and HTTPS-only refresh cookie policy |
| `BREVO_API_KEY`, `BREVO_SENDER_EMAIL`, `BREVO_SENDER_NAME` | Transactional email configuration. Key and sender address are required settings. |
| `PASSWORD_RESET_OTP_EXPIRE_MINUTES`, `PASSWORD_RESET_OTP_MAX_ATTEMPTS` | Reset-code lifetime and attempt limit |
| `NVIDIA_API_KEY` | Platform key for NVIDIA reasoning and embeddings |
| `AI_CREDENTIALS_ENCRYPTION_KEY` | Stable encryption key for personal provider credentials. Preserve it when restoring the database. |
| `EMBEDDING_PROVIDER`, `EMBEDDING_MODEL`, `EMBEDDING_DIMENSIONS`, `EMBEDDING_BATCH_SIZE` | Enable with `nvidia`, `nvidia/nemotron-3.5-embed-1b`, 2048 dimensions. Default batch size is 32. |
| `PLATFORM_COMPLETION_QUOTA`, `PLATFORM_EMBEDDING_QUOTA` | JSON policies with positive `user_requests`, `global_requests` and `window_seconds`. Completion optionally reserves output tokens. Supply deployment-specific limits. |
| `FORGEPATH_INVESTIGATION_REQUIRE_BYOK` | Require personal credentials for investigation completion |
| `WORKSPACE_ALLOWED_ROOTS`, `WORKSPACE_ROOT_OWNERS` | Administrator-controlled legacy workspace access; individual roots need owner assignments |
| `FORGEPATH_ALLOW_DIRECT_PROJECT_TESTS` | Trusted local opt-in for synchronous execution. Queued worker execution is the default. |

The managed language model is `nvidia/nemotron-3-ultra-550b-a55b`. Settings also supports personal NVIDIA, OpenAI, Anthropic and Hugging Face credentials. A personal-key failure must surface to the user. The semantic index uses its configured embedding model independently; replacement indexing needs consent. See [platform quota accounting](docs/platform-ai-quota.md).

Start PostgreSQL and inspect the database revision:

```powershell
docker compose up -d db
python -B -m alembic heads
python -B -m alembic current
```

Back up an existing database before upgrading. After reviewing and approving the migration, run `python -B -m alembic upgrade head` and check `current` again. Run each process below in a **separate activated backend terminal**:

```powershell
python -B -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

```powershell
python -B -m app.services.project_review_worker
```

```powershell
python -B -m app.services.test_execution.worker
```

Starting a review worker can consume an already authorized review and call a provider. Start Vite from the frontend repository. Use one API and one snapshot storage configuration.

## Docker deployment and sandbox images

Build runner images on the test worker's Docker engine before using each runner:

```powershell
docker build -f sandbox/Dockerfile.pytest -t forgepath-pytest-sandbox:dev sandbox
docker build -f sandbox/Dockerfile.npm -t forgepath-npm-sandbox:dev sandbox
docker build -f sandbox/Dockerfile.go -t forgepath-go-sandbox:dev sandbox
```

For an all-Compose deployment, first drain and stop local application processes. Keep both repositories side by side. Validate with `docker compose config --quiet`, build with `docker compose build backend frontend review-worker test-worker`, and start `db`. After operator approval use `docker compose run --rm migrate`. Start the application with `docker compose up -d backend frontend review-worker` and enable queued tests with `docker compose --profile test-worker up -d test-worker`. Inspect `docker compose ps`. Compose uses container storage paths; switching between local and Compose modes requires planning for the private data volume.

The test worker accepts predefined runners, serializes claims and verifies cleanup. The sandbox disables networking and applies user, capability, process, CPU and memory restrictions. The worker's Docker socket gives it considerable authority over its engine. Isolate that engine from production services before accepting untrusted workloads.

## Verification and operations

```powershell
python -B -m pytest -q --tb=short -p no:cacheprovider
python -B scripts/check_workspace_security.py
```

PostgreSQL integration tests require `FORGEPATH_M10_TEST_DATABASE_URL` targeting a dedicated disposable test database. The fixture restricts the host, port, role and database name and applies migrations **to that test database**. Real sandbox checks require an explicitly enabled Docker test environment. Review skips separately from passing tests.

| Symptom | First check |
|---|---|
| Queue wait grows while execution duration stays empty | Inspect worker heartbeat, job phase, Docker access and the worker terminal. The timeout begins with execution. |
| Cleanup blocked after interruption | Restore access to the same Docker engine and let the worker verify removal. Preserve the job and lease evidence. |
| Snapshot missing or stale | Compare project and snapshot IDs, API/worker storage roots, and any pending publication. Re-snapshot the verified folder when prompted. |
| Platform AI returns 429 or 503 | Check quota windows, configured allowances, database health and credential ownership before authorizing another request. |
| Tests pass on a snapshot but a patch is still pending | Inspect the execution target and candidate hashes. A saved-snapshot result describes the original tree. |

For private beta, restrict ingress and registration, terminate HTTPS at a trusted endpoint, configure cookie and origin policies, and monitor database health, worker heartbeat, stale leases and provider failures. Back up PostgreSQL, private snapshots, SQLite data, relevant vector collections and encryption-key recovery material together. Rehearse restoration into an isolated environment. Live mid-execution interruption and interrupted browser upload still need operational verification. See the [execution boundary audit](docs/security/execution-surface-audit.md) and [review recovery notes](docs/security/review-job-recovery.md).
