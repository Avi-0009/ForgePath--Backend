# ForgePath Backend

![ForgePath backend banner](docs/images/forgepath-banner.png)

[![Python](https://img.shields.io/badge/Python-3.13-3776AB)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)](https://fastapi.tiangolo.com/)
[![PostgreSQL](https://img.shields.io/badge/Database-PostgreSQL-4169E1)](https://www.postgresql.org/)
[![Docker](https://img.shields.io/badge/Sandbox-Docker-2496ED)](https://www.docker.com/)

[Live application](https://forgepath-frontend.vercel.app/) · [API documentation](https://forgepath-backend.onrender.com/docs) · [Frontend repository](https://github.com/Avi-0009/ForgePath--Frontend)

ForgePath turns a local folder into an engineering workspace. The API saves source snapshots, gathers AI review findings, and tracks a proposed change through planning, human decisions and exact test evidence when execution is available. Approved source changes are applied by the browser to the verified local folder.

## What the hosted service supports

- **Accounts and email.** Public registration requires email verification before engineering access. Brevo delivers branded verification and password-reset emails with six-digit codes, configured expiry and a plain-text alternative.
- **Import and synchronization.** Upload eligible source into an owner-scoped snapshot with recorded hashes. Reopen a saved project, reconnect its local folder, or synchronize a new snapshot after applying an approved patch.
- **Review and Investigation.** Initial reviews run through a supervised worker. Keyword search and source-backed Investigation use saved project source. Hosted PostgreSQL persists snapshots, conversations, findings, task state and job evidence.
- **Patches and approvals.** Convert a finding into a task, explicitly approve planning and the plan, inspect the proposed diff, and decide on approval. The backend rechecks identities and required test evidence before allowing browser-local application. Earlier decisions and evidence retain their original snapshot and patch identities.
- **Workflow Guide.** The authenticated frontend route `/guide` explains each workflow, its prerequisites, expected outcomes and alternative next steps.

Hosted Test Lab exposes saved evidence and comparisons. Public registration mode disables both queued and direct execution. The hosted runner is pytest. Local deployments can enable configured pytest, npm and Go runners. Optional semantic search requires managed embedding capacity and a compatible index. Contextual onboarding and additional hosted runners are deferred.

## Architecture

```mermaid
flowchart LR
  UI[React on Vercel] -->|same-origin API| API[FastAPI on Render]
  UI -->|approved local write| Folder[Selected folder]
  API --> DB[(PostgreSQL)]
  Review[Review worker] --> DB
  Review --> AI[Configured AI provider]
  API --> AI
  API --> Mail[Brevo]
  API -->|optional semantic index| Chroma[(Chroma)]
  Tests[Test Lab worker] --> DB
  Tests --> Sandbox[Isolated Docker runner]
```

The backend uses Python 3.13, FastAPI, async SQLAlchemy, asyncpg and Alembic. PostgreSQL stores hosted records and source. Local snapshots can use private filesystem storage, and local conversations default to SQLite. Semantic index persistence is managed separately from source and conversations.

| Location | Responsibility |
| --- | --- |
| `app/api/v1/routes/` | Sessions, email verification, project APIs, decisions and job evidence |
| `app/models/`, `app/schemas/`, `app/db/` | Persistence, request contracts and database sessions |
| `app/services/` | Snapshot publication, reviews, Investigation, patch checks and email rendering |
| `app/services/test_execution/`, `sandbox/` | Worker claims, sandbox runners, evidence and recovery |
| `alembic/versions/`, `tests/` | Schema revisions and verification |

### AI providers

Users configure personal NVIDIA, OpenAI, Anthropic or Hugging Face credentials in **Settings**. Hosted initial reviews require personal OpenAI. Hosted Investigation requires a personal provider. Personal keys are encrypted server-side. ForgePath’s managed provider is NVIDIA. Managed completion and embedding requests require their own budgets, and personal credential failures are returned to the user without switching providers. [Platform quota design](docs/platform-ai-quota.md)

## Windows development

Use Python 3.13, Docker Desktop with Linux containers, and the sibling [frontend checkout](https://github.com/Avi-0009/ForgePath--Frontend#local-development).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -B -m pip install -r requirements.txt
```

Set local values using the checked-in [.env.example](.env.example) as a PostgreSQL and Compose starting point. Keep the local `.env` outside Git and use the same database and snapshot store for the API and any workers.

| Configuration | Local value or purpose |
| --- | --- |
| `POSTGRES_DB`, `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_PORT` | Local Compose database values. Match `DATABASE_URL`, usually `postgresql+asyncpg://<user>:<url-encoded-password>@127.0.0.1:5433/<database>`. |
| `JWT_SECRET_KEY`, `PASSWORD_RESET_SECRET_KEY` | Independent secrets of at least 32 characters. |
| `CORS_ORIGINS`, `TRUSTED_HOSTS`, `REFRESH_COOKIE_SECURE` | Match the local frontend origin, such as `https://localhost:5173`, and retain secure refresh cookies for HTTPS. |
| `BREVO_API_KEY`, `BREVO_SENDER_EMAIL`, `BREVO_SENDER_NAME` | Server-side email settings. Use an authorized sender for live delivery. `PASSWORD_RESET_OTP_EXPIRE_MINUTES` controls expiry for both email types. |
| `PROJECT_SNAPSHOT_BACKEND`, `PROJECT_SNAPSHOT_DIRECTORY` | Use `filesystem` with a private directory outside the source tree, or select `postgresql`. |
| `PROJECT_CONVERSATION_BACKEND`, `FORGEPATH_CONVERSATION_DB` | Choose `sqlite` or `postgresql`. SQLite uses a private local path. Changing the backend does not import SQLite history. |
| `AI_CREDENTIALS_ENCRYPTION_KEY`, `NVIDIA_API_KEY` | Credential encryption and optional managed AI access. |
| `PLATFORM_COMPLETION_QUOTA`, `PLATFORM_EMBEDDING_QUOTA` | Separate bounded policies for managed requests. An unset policy blocks that operation. |

Start PostgreSQL and migrate the **local** database. Back up an existing database and review pending revisions before upgrading.

```powershell
docker compose up -d db
python -B -m alembic heads
python -B -m alembic current
python -B -m alembic upgrade head
python -B -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Run optional workers in separate activated backend terminals after configuring the database, snapshot storage and any required runner images.

```powershell
python -B -m app.services.project_review_worker
python -B -m app.services.test_execution.worker
```

Build only the Docker runner images you intend to use. The review worker can process already authorized jobs and call a provider.

```powershell
docker build -f sandbox/Dockerfile.pytest -t forgepath-pytest-sandbox:dev sandbox
docker build -f sandbox/Dockerfile.npm -t forgepath-npm-sandbox:dev sandbox
docker build -f sandbox/Dockerfile.go -t forgepath-go-sandbox:dev sandbox
```

## Operations and checks

Public registration uses `FORGEPATH_PUBLIC_REGISTRATION_ENABLED`, a bounded `FORGEPATH_PUBLIC_EMAIL_BUDGET` for verification and recovery, and `FORGEPATH_PUBLIC_REVIEW_HOURLY_LIMIT` when hosted review submissions are enabled. Set `PROJECT_TEST_SUBMISSIONS_ENABLED=false` and `FORGEPATH_ALLOW_DIRECT_PROJECT_TESTS=false` on the public deployment. Test containers use predefined runners and run with network, privilege and resource restrictions.

If a local worker is unavailable, inspect its heartbeat and job history before retrying. Queue wait and runner duration are separate. For a failed browser synchronization, verify the local file and the exact approved task before retrying. Preserve the original job evidence. [Execution boundary](docs/security/execution-surface-audit.md) · [Review recovery](docs/security/review-job-recovery.md)

```powershell
python -B -m pytest -q -p no:cacheprovider
python -B scripts/check_workspace_security.py
```

PostgreSQL integration checks require `FORGEPATH_M10_TEST_DATABASE_URL` for a dedicated disposable database. Real sandbox checks require an explicitly enabled Docker test environment. Production database connectivity can be checked through the [database health endpoint](https://forgepath-backend.onrender.com/health/db).
