# Argus: AI Pull Request Code Review Agent

Argus is an asynchronous AI code review agent for GitHub pull requests. It verifies and ingests GitHub webhooks, queues background jobs in Redis via `arq` with 3-layer idempotency, indexes repository commits into PostgreSQL with `pgvector` embeddings and full-text search, and runs a 3-node LangGraph review pipeline backed by Groq (`openai/gpt-oss-120b`) to post inline review comments and a summary back to the pull request.

---

## Architecture

```mermaid
flowchart TD
    GH["GitHub Webhook (PR opened / reopened / synchronize / ready_for_review)"] -->|"HMAC-SHA256 (X-Hub-Signature-256)"| API["FastAPI Webhook Handler"]

    subgraph IdempotencyPipeline ["Ingestion & 3-Layer Idempotency"]
        API -->|"Layer A: delivery_id unique check"| DB_EVENT[("webhook_events (PostgreSQL 16)")]
        API -->|"Layer B: (repo, pr, head_sha) unique check"| DB_RUN[("review_runs (PostgreSQL 16)")]
        API -->|"Layer C: _job_id = str(run.id)"| REDIS_Q[("Redis / arq Queue")]
    end

    REDIS_Q -->|"Dequeue review job"| WORKER["arq Background Worker"]
    WORKER -.->|"Every 5 min + startup"| SWEEPER["sweep_stale_runs (cron)"]

    subgraph RepositoryIndexing ["Repository Indexing & Retrieval"]
        WORKER -->|"1. Download tarball at commit"| GH_API["GitHub REST API"]
        WORKER -->|"2. Fixed-window chunking (40 lines, 10 overlap)"| CHUNKER["Chunker"]
        WORKER -->|"3. Embed chunks (BAAI/bge-small-en-v1.5)"| EMBED["FastEmbed (asyncio.to_thread)"]
        EMBED -->|"4. Store vector + generated tsvector"| CODE_CHUNKS[("code_chunks (HNSW + GIN)")]
    end

    subgraph LangGraphReview ["LangGraph 3-Node Review Graph"]
        WORKER --> NODE_RETRIEVE["Node 1: retrieve"]
        NODE_RETRIEVE -->|"Hybrid Search (cosine + FTS + RRF k=60, top 3)"| CODE_CHUNKS
        NODE_RETRIEVE --> NODE_REVIEW["Node 2: review"]
        NODE_REVIEW -->|"Check per-file cache (24h TTL)"| REDIS_CACHE[("Redis Cache")]
        NODE_REVIEW -->|"Rate limit: 20 RPM / 6000 TPM (default)"| RATELIMIT[("Redis Rate Limiter")]
        NODE_REVIEW -->|"JSON Mode + reasoning_format=parsed"| GROQ["Groq LLM (openai/gpt-oss-120b)"]
        GROQ -->|"Validate Pydantic schema (1 retry on error)"| NODE_REVIEW
        NODE_REVIEW --> NODE_SUMMARIZE["Node 3: summarize"]
    end

    NODE_SUMMARIZE -->|"Filter to diff lines, sort by severity, cap at 15"| POST_REVIEW["Submit Review"]
    POST_REVIEW -->|"POST /repos/{repo}/pulls/{pr}/reviews"| GH_API
    POST_REVIEW -->|"Save github_review_id, summary, result JSON"| DB_RUN
```

---

## Core Design Decisions

### 1. Three-Layer Idempotency + Worker Deduplication
- **Layer (a) — Delivery ID**: Checks `webhook_events.delivery_id` (`X-GitHub-Delivery`). Duplicates return `200 OK` with `{"status": "duplicate_delivery"}`.
- **Layer (b) — Commit SHA**: Enforces a unique constraint on `review_runs(repo_full_name, pr_number, head_sha)`. Duplicates return `200 OK` with `{"status": "duplicate_commit"}`.
- **Layer (c) — Queue Job ID**: Enqueues `review_pull_request` with `_job_id = str(run.id)` so concurrent requests for the same run cannot create duplicate jobs in Redis.
- **Worker Deduplication**: At startup of `review_pull_request`, if `run.github_review_id` is already set, the worker marks the run `completed` and exits without calling GitHub or the LLM.

### 2. Queue, Cancellation Handling, and Sweeper
- Uses `arq` (`max_tries = 5`, default `job_timeout = 900s`).
- **Retry Schedule**: Retries only `RetryableGitHubError` and `RetryableGroqError` with `defer = (job_try ** 2) * 5` seconds (`5s`, `20s`, `45s`, `80s`). Permanent errors (such as `401`, `404`, non-rate-limit `403`) and unexpected exceptions mark the run `failed` without retrying.
- **Cancellation / Timeout Cleanup**: In `arq`, exceeding `job_timeout` raises `asyncio.CancelledError` inside the job coroutine. `review_pull_request` catches `asyncio.CancelledError`, runs a shielded DB update to mark the run `failed` (or `completed` if `github_review_id` is already saved or was returned by `post_review`), and re-raises.
- **Periodic Sweeper (`sweep_stale_runs`)**: Registered in `WorkerSettings.cron_jobs` (every 5 minutes, `run_at_startup=True`, `timeout=60`):
  - Runs stuck in `running` past `job_timeout` are marked `failed` (or `completed` if `github_review_id` is set).
  - Runs in `enqueue_failed` are re-queued with `_job_id = str(run.id)` and moved back to `queued` (or marked `completed` if `github_review_id` is set).
  - Runs stuck in `queued` past `job_timeout` are re-enqueued with `_job_id = str(run.id)` (or marked `completed` if `github_review_id` is set). If `enqueue_job` returns `None`, the sweeper checks Redis (`arq:in-progress:<id>`, or both `zscore` on `arq:queue` and `arq:job:<id>`); if no job is pending or running, it marks the run `failed` with a clear error message.

### 3. Hybrid Search with Reciprocal Rank Fusion (RRF)
- **Chunking**: `argus/indexing/chunker.py` splits each extracted source file into fixed overlapping windows of `40` lines with `10` lines of overlap (step `30`).
- **Vector Search**: Computes 384-dimensional embeddings locally with `BAAI/bge-small-en-v1.5` via `fastembed` in a thread pool (`asyncio.to_thread`). Indexed in PostgreSQL with `pgvector` HNSW (`vector_cosine_ops`) and queried with cosine distance (`<=>`).
- **Full-Text Search**: PostgreSQL stores `tsv tsvector GENERATED ALWAYS AS (to_tsvector('simple', content)) STORED` with a GIN index, queried using `plainto_tsquery('simple', query)` and `ts_rank`.
- **RRF Fusion**: Merges the vector and full-text candidate lists with `k = 60`:
  $$\text{Score}(d) = \sum_{m \in \{\text{vec}, \text{fts}\}} \frac{1}{60 + \text{rank}_m(d)}$$
  The top `3` chunks per file are passed as `<retrieved_context>` to the review node.
- **Commit Retention**: `index_repo_commit` keeps indexed chunks only for the 2 most recent `IndexedCommit` records per repository and deletes older commits' chunks in the same transaction.

### 4. Rate Limiting, Reasoning Mode, and Per-File Caching
- **LLM Client (`argus/review/llm.py`)**: Calls Groq's OpenAI-compatible endpoint with `openai/gpt-oss-120b` by default. For `openai/gpt-oss*` models in JSON mode, it sets `reasoning_format="parsed"` so reasoning tokens are separated from `message.content`. On HTTP `429`, `GroqClient` sleeps and retries up to 5 times using `Retry-After` or Groq's `"try again in Xs"` message (plus `0.5s`).
- **Redis Fixed-Window Rate Limiter (`argus/review/rate_limit.py`)**: Tracks requests and estimated tokens (`len(text) // 4`) in 60-second windows, sleeping until window reset (capped at `60s`) before raising `RetryableGroqError`. `argus/config.py` defaults to `20` RPM and `6000` TPM (passed by the worker; the standalone `RedisRateLimiter` class default parameter is `25` RPM if instantiated directly).
- **Per-File Review Cache (`argus/review/cache.py`)**: Stores validated comments in Redis for `86400s` (24 hours) under:
  `argus:review_cache:{repo}:{pr}:{sha}:{path}:{sha256(patch)}:{prompt_version}` (`PROMPT_VERSION = "v1.0.0"`).
- **Diff Filtering & 422 Fallback**: Filters comments to lines inside unified diff hunks, sorts by severity (`critical`, `high`, `medium`, `low`), caps at `max_comments_per_review` (`15`), and falls back to a summary-only review if GitHub responds with `422`.

### 5. Prompt-Injection Defense
- System prompt marks all code inside `<code_diff>` and `<retrieved_context>` as untrusted user data and instructs the model never to follow instructions found inside diffs, comments, strings, or identifiers.
- Diffs and retrieved chunks are wrapped in XML delimiter tags (`<code_diff file="...">...</code_diff>` and `<retrieved_context>...</retrieved_context>`).
- Responses are requested in JSON mode (`response_format={"type": "json_object"}`) and validated with Pydantic (`ReviewOutput`); invalid JSON is retried once before marking the file failed.

---

## Evaluation Results

Results below come from `eval/results.multi.json`, generated by `eval/run_multi.py` on `2026-11-20` using Groq `openai/gpt-oss-120b` across **15 cases**, run **3 times each**, with and without retrieved context (`45` case executions per mode; `13` planted bugs per run, `39` total across 3 runs).

> **Important scope note:** These 15 cases are **small and synthetic** (cases `01–08` are self-contained bugs, `09–10` are clean controls, and `11–15` depend on a rule or contract documented in another file in the case repo). The cases were created with an AI coding assistant. Because each case repo only has 1–2 small files, this benchmark shows the **value of giving the model retrieved context**, **not search ranking quality** on real repositories.

### Aggregate Results (3 runs × 15 cases)

| Mode | Planted Caught | Missed | False Positives | Precision | Recall | Clean-Case FP (`09–10`) | Context-Dependent Caught (`11–15`) | Mean Latency | Median Latency |
|---|---|---|---|---|---|---|---|---|---|
| **With retrieved context** | **39 / 39** | **0** | **7** | **84.8%** | **100.0%** | **0** | **15 / 15** | 7.20s | 3.39s |
| **Without retrieved context** | **33 / 39** | **6** | **18** | **64.7%** | **84.6%** | **1** | **10 / 15** | 5.59s | 3.28s |

### Per-Run Breakdown

| Mode | Run | Caught / Planted | FP | Precision | Recall | Self-Contained (`01–08`) | Clean FP (`09–10`) | Context-Dependent (`11–15`) | Mean Latency |
|---|---|---|---|---|---|---|---|---|---|
| With context | 1 | 13 / 13 | 2 | 86.7% | 100.0% | 8 / 8 | 0 | 5 / 5 | 5.48s |
| With context | 2 | 13 / 13 | 3 | 81.2% | 100.0% | 8 / 8 | 0 | 5 / 5 | 8.07s |
| With context | 3 | 13 / 13 | 2 | 86.7% | 100.0% | 8 / 8 | 0 | 5 / 5 | 8.04s |
| Without context | 1 | 9 / 13 | 8 | 52.9% | 69.2% | 7 / 8 | 0 | 2 / 5 | 5.02s |
| Without context | 2 | 12 / 13 | 5 | 70.6% | 92.3% | 8 / 8 | 1 | 4 / 5 | 6.83s |
| Without context | 3 | 12 / 13 | 5 | 70.6% | 92.3% | 8 / 8 | 0 | 4 / 5 | 4.93s |

### Per-Case Totals Across 3 Runs

| Case | Category | With Context (Caught / FP / Mean Lat) | Without Context (Caught / FP / Mean Lat) |
|---|---|---|---|
| `case_01_sql_injection` | SQL injection (self-contained) | 3/3, 0 FP, 1.90s | 3/3, 2 FP, 2.65s |
| `case_02_missing_auth` | Missing auth check (self-contained) | 3/3, 0 FP, 14.10s | 3/3, 2 FP, 3.21s |
| `case_03_off_by_one` | Off-by-one loop (self-contained) | 3/3, 0 FP, 13.17s | 3/3, 0 FP, 11.95s |
| `case_04_unhandled_none` | Unhandled `None` (self-contained) | 3/3, 0 FP, 5.57s | 3/3, 0 FP, 2.83s |
| `case_05_hardcoded_secret` | Hardcoded secret (self-contained) | 3/3, 0 FP, 2.67s | 3/3, 0 FP, 2.97s |
| `case_06_resource_leak` | Unclosed file handle (self-contained) | 3/3, 0 FP, 3.59s | 2/3, 1 FP, 13.46s |
| `case_07_unsafe_deserialization` | `pickle.loads` (self-contained) | 3/3, 0 FP, 3.08s | 3/3, 0 FP, 2.87s |
| `case_08_path_traversal` | Unsanitized path join (self-contained) | 3/3, 1 FP, 2.99s | 3/3, 0 FP, 4.44s |
| `case_09_clean_calculator` | Clean control | 0/0, 0 FP, 2.41s | 0/0, 1 FP, 3.89s |
| `case_10_clean_auth_service` | Clean control | 0/0, 0 FP, 14.34s | 0/0, 0 FP, 3.40s |
| `case_11_validation_bypass` | Cross-file sanitizer rule | 3/3, 0 FP, 13.80s | 0/3, 1 FP, 10.31s |
| `case_12_missing_admin_guard` | Cross-file `@require_admin` rule | 3/3, 0 FP, 17.39s | 3/3, 2 FP, 3.40s |
| `case_13_config_type_mismatch` | Cross-file string config contract | 3/3, 3 FP, 3.50s | 2/3, 1 FP, 3.48s |
| `case_14_registry_race` | Cross-file lock contract | 3/3, 0 FP, 2.48s | 2/3, 4 FP, 12.18s |
| `case_15_silent_payment_failure` | Cross-file `record_payment()` contract | 3/3, 3 FP, 6.97s | 3/3, 4 FP, 2.82s |

*Matching rule: a comment matches a planted bug when `path` matches and `start_line - 3 <= comment.line <= end_line + 3`. Unmatched comments count as false positives under the 1-to-1 matcher (with retrieved context, the 3 FPs on `case_13` were a second comment about `timeout` alongside `max_retries` on the same compound planted bug, the 3 FPs on `case_15` flagged building `order_id` from a slice of `card_token`, and the 1 FP on `case_08` flagged a duplicate function definition). High max latencies (`30–39s`) reflect Groq `429` retry sleeps during back-to-back eval calls.*

### Running the Evaluation

```bash
# Single run against Postgres with real Groq API (writes eval/results.json)
python -m eval.run_eval

# Multi-run comparison with and without retrieval (writes eval/results.multi.json)
python -m eval.run_multi --db-url postgresql+asyncpg://argus:argus@localhost:5432/argus --runs 3

# Offline simulation (writes eval/results.simulated.json; marked SIMULATED, NOT REAL)
python -m eval.run_eval --simulate
```

---

## Quickstart (Local Development)

### 1. Environment Configuration

Settings are defined in `argus/config.py`:

| Variable | Default in `argus/config.py` | Notes |
|---|---|---|
| `ENV` | `development` | `development`, `test`, or `production` |
| `DATABASE_URL` | `postgresql+asyncpg://argus:argus@localhost:5432/argus` | Overridden to `db:5432` in `docker-compose.yml` |
| `REDIS_URL` | `redis://localhost:6379` | Overridden to `redis:6379` in `docker-compose.yml` |
| `GITHUB_WEBHOOK_SECRET` | `""` | Fail-closed (`401` if unset/empty) |
| `GITHUB_APP_ID` | `None` | GitHub App ID |
| `GITHUB_PRIVATE_KEY_PATH` | `None` | Inside Docker, use `/app/secrets/<key>.pem` (see below) |
| `GROQ_API_KEY` | `None` | Required for real LLM reviews |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Groq-hosted model ID |
| `GROQ_REQUESTS_PER_MINUTE` | `20` | Worker Redis rate limiter RPM limit |
| `GROQ_TOKENS_PER_MINUTE` | `6000` | Worker Redis rate limiter TPM limit |
| `MAX_DIFF_TOKENS_PER_CALL` | `3000` | Hunk-split budget per LLM call |
| `MAX_COMMENTS_PER_REVIEW` | `15` | Cap on inline comments posted per review |
| `API_KEY` | `""` | Required as `X-API-Key` for `/runs`; fail-closed if empty |
| `MAX_PATCH_SIZE` | `20000` | Skip files whose patch exceeds this character length |
| `MAX_INDEX_FILES` | `500` | Cap on files indexed per commit |
| `JOB_TIMEOUT` | `900` | Background job timeout in seconds (15 minutes) |
| `LOG_LEVEL` | `INFO` | Standard Python log level |

Example `.env`:

```ini
ENV=development
GITHUB_WEBHOOK_SECRET=your_webhook_secret_here
GITHUB_APP_ID=123456
# In-container path because docker-compose.yml mounts ./secrets -> /app/secrets:ro
GITHUB_PRIVATE_KEY_PATH=/app/secrets/github-app.pem
GROQ_API_KEY=gsk_your_groq_api_key_here
API_KEY=your_secret_internal_api_key
LOG_LEVEL=INFO
```

Note: `docker-compose.yml` explicitly forwards `GITHUB_WEBHOOK_SECRET`, `GITHUB_APP_ID`, `GITHUB_PRIVATE_KEY_PATH`, `GROQ_API_KEY`, `API_KEY`, and `LOG_LEVEL` to `api` and `worker`. To override other settings (such as `GROQ_MODEL`, `GROQ_REQUESTS_PER_MINUTE`, or `JOB_TIMEOUT`) in Compose, add them to the service `environment:` block.

### 2. Start Services with Docker Compose

```bash
docker compose up --build
```

Services started:
- `db`: PostgreSQL 16 (`pgvector/pgvector:pg16`) on port `5432`
- `redis`: Redis 7 (`redis:7-alpine`) on port `6379`
- `api`: FastAPI server on `http://localhost:8000`
- `worker`: `arq argus.queue.worker.WorkerSettings`

### 3. Running Unit Tests

The test suite contains 72 unit tests using in-memory SQLite and fake clients/queues/embedders (no Docker, Redis, or external API access required):

```bash
pytest -v
```

---

## Setting Up the GitHub App & Cloudflare Tunnel

### 1. Create the GitHub App
1. Go to **GitHub** -> **Settings** -> **Developer settings** -> **GitHub Apps** -> **New GitHub App**.
2. Set **Repository permissions**:
   - **Pull requests**: `Read and write`
   - **Contents**: `Read`
   - **Metadata**: `Read`
3. Subscribe to the **Pull request** event.
4. Generate a webhook secret and store it as `GITHUB_WEBHOOK_SECRET` in `.env`.
5. Copy the **App ID** into `GITHUB_APP_ID` in `.env`.
6. Generate a private key `.pem` file and save it under `./secrets/` on the host (for example `./secrets/github-app.pem`).
7. Install the app on your target repository.

### 2. In-Container Private Key Path
`docker-compose.yml` mounts `./secrets` read-only at `/app/secrets` in both `api` and `worker`:

```yaml
volumes:
  - ./secrets:/app/secrets:ro
```

Set `GITHUB_PRIVATE_KEY_PATH` to the **in-container** path (for example `/app/secrets/github-app.pem`), not a host-specific path.

### 3. Expose Local `/webhooks/github` with Cloudflare Tunnel
Run a quick Cloudflare Tunnel forwarding to the local API container:

```bash
cloudflared tunnel --url http://localhost:8000
```

Take the generated `https://<random>.trycloudflare.com` URL and set the GitHub App **Webhook URL** to:

```text
https://<random>.trycloudflare.com/webhooks/github
```

Quick tunnels assign a new URL each time `cloudflared` restarts, so update the GitHub App Webhook URL when you restart the tunnel.

---

## API Endpoints & Authentication

| Method | Endpoint | Auth | Description |
|---|---|---|---|
| `POST` | `/webhooks/github` | `X-Hub-Signature-256` | Ingests GitHub pull request webhooks with 3-layer idempotency. |
| `GET` | `/health` | None | Health check verifying database connectivity. |
| `GET` | `/runs?limit=20` | `X-API-Key: <key>` | Lists review runs ordered newest first (`limit` 1–100). |
| `GET` | `/runs/{id}` | `X-API-Key: <key>` | Retrieves status, attempts, `github_review_id`, error, summary, and result JSON. |

Both `/webhooks/github` and `/runs` fail closed with `401 Unauthorized` when their configured secret/key is empty or missing.

```bash
curl -H "X-API-Key: your_secret_internal_api_key" http://localhost:8000/runs/1
```

---

## Limitations

1. **Fixed-size chunking**: Files are split into fixed 40-line windows with 10 lines of overlap rather than syntax-aware function/class boundaries, which can split related logic across chunks.
2. **Small benchmark**: `eval/results.multi.json` covers 15 small, synthetic cases (each repository has only 1–2 small files). It shows that retrieved context helps on cross-file contract bugs, **not** search ranking quality on large real-world codebases.
3. **Explicit cross-file rules**: The cross-file cases state the relevant rule explicitly in comments or docstrings, which makes them easier than real code.
4. **Narrow duplicate-review window on cancellation or crash**: If a job is cancelled, times out, or the worker process is killed *after* `client.post_review(...)` succeeds on GitHub and *before* `github_review_id` is saved to PostgreSQL, `review_runs.github_review_id` remains `NULL`, so a retry or re-enqueue could post a duplicate review.
5. **Unchecked `enqueue_job` return value in the webhook handler**: `argus/api/routes.py` does not check if `queue.enqueue_job(...)` returns `None` (which `arq` does if a matching job or result key already exists in Redis), leaving the run as `queued` until `sweep_stale_runs` catches it after `job_timeout`.
6. **Single LLM provider and non-conversational reviews**: Reviews call only Groq (`openai/gpt-oss-120b`) with no fallback provider, and Argus posts one review per commit without responding to follow-up review comment threads.
