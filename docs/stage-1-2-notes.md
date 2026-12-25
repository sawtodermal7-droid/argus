# Stage 1-2 Notes: Skeleton & Webhook Ingestion Pipeline

## Interview-Style Explanations & Key Architecture Decisions

### 1. Why 3 Layers of Idempotency?
In a webhook-driven production architecture, network retries, concurrent deliveries, and rapid user interactions can easily cause duplicate work if not guarded at every boundary:

1. **Layer (a) - Delivery Deduplication (`X-GitHub-Delivery`)**:
   - GitHub delivers every webhook event with a unique UUID header `X-GitHub-Delivery`.
   - If GitHub's HTTP client times out or encounters a network glitch, it automatically retries sending the same delivery.
   - By querying our `webhook_events` table before doing heavy work, we can immediately return `200 OK (duplicate_delivery)` without re-processing.
   - In the database, `delivery_id` is indexed and marked `unique=True` so concurrent deliveries are caught by a database constraint.

2. **Layer (b) - Commit Deduplication `(repo_full_name, pr_number, head_sha)`**:
   - Webhook events like PR `opened`, `synchronize`, and `ready_for_review` can fire in rapid succession for the exact same commit.
   - Running an AI review consumes expensive LLM API credits and rate limits. Reviewing the same code state twice provides no user value.
   - Our `review_runs` table enforces a database `UniqueConstraint("repo_full_name", "pr_number", "head_sha")`. If a run already exists for this commit, we return `200 OK (duplicate_commit)` and skip queueing.

3. **Layer (c) - Queue Deduplication (`_job_id = str(run.id)`)**:
   - Even if two webhook requests slip through an application-level check concurrently, Redis and `arq` enforce uniqueness on the job ID.
   - Setting the arq `_job_id` equal to the review run's ID guarantees that Redis will never enqueue or execute duplicate worker jobs for the same run.

---

### 2. Why Constant-Time HMAC Verification Before Parsing JSON?
- **Security against timing attacks**: A naive string comparison (`==`) stops at the first mismatched byte, allowing attackers to progressively guess HMAC tokens by measuring response latency. `hmac.compare_digest` takes constant time regardless of where mismatches occur.
- **Fail-Closed Default**: If `GITHUB_WEBHOOK_SECRET` is unset or empty, the verification immediately returns `False` (401 Unauthorized), preventing accidental open webhooks in misconfigured environments.
- **Denial of Service Prevention**: Signature verification is computed directly on raw incoming request bytes (`await request.body()`) before JSON deserialization. Unauthenticated payloads are dropped immediately without paying the CPU or memory cost of parsing large JSON trees.

---

### 3. Why `pydantic-settings` & App Factory (`create_app`)?
- **12-Factor Configuration**: Environment variables are strictly parsed, type-checked, and validated at startup. Missing or malformed configurations fail fast.
- **Isolated Unit Testing**: Rather than relying on global singletons, `create_app(settings, queue, engine, sessionmaker)` allows tests to inject an in-memory SQLite database and a `FakeQueue`. Tests run in under a second with zero Docker or network dependencies.

---

### 4. Why `arq` for the Background Worker?
- **Async-Native & Lightweight**: Unlike Celery, `arq` is built specifically for Python `asyncio` and Redis. It runs inside the same event loop paradigm as FastAPI and asyncpg without complex thread pools.
- **Quadratic Backoff Retries**: Transient failures (rate limits, network hiccups) retry up to 5 times with increasing delays:
  $$\text{defer} = \text{job\_try}^2 \times 5 \text{ seconds}$$
  - Try 1: 5s delay
  - Try 2: 20s delay
  - Try 3: 45s delay
  - Try 4: 80s delay
  - Try 5: Permanent failure recorded in DB (`status = "failed"` with full error message).

---

### 5. Why SQLite Compatibility for Unit Tests?
- Running unit tests against a real Postgres container slows down developer feedback loops and breaks CI environments that lack Docker-in-Docker capabilities.
- All models use standard SQLAlchemy types with `StaticPool` for in-memory SQLite async testing.
- When Postgres-specific features (such as `pgvector` and `tsvector` indexes) are introduced in later stages, they will be scoped conditionally to execute only when the engine dialect is PostgreSQL.
