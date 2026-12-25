# Argus: AI Pull Request Code Review Agent

Argus is an asynchronous AI code review agent for GitHub pull requests. It verifies and ingests GitHub webhooks, queues background jobs in Redis via `arq` with 3-layer idempotency, indexes repository commits into PostgreSQL with `pgvector` embeddings and full-text search, and runs a 3-node LangGraph review pipeline backed by Groq (`openai/gpt-oss-120b`) to post inline review comments and a summary back to the pull request.Example review



!\[Argus flagging an SQL injection on a pull request](docs/review.png)

\---

## Architecture

```mermaid
flowchart TD
    GH\["GitHub Webhook (PR opened / reopened / synchronize / ready\_for\_review)"] -->|"HMAC-SHA256 (X-Hub-Signature-256)"| API\["FastAPI Webhook Handler"]

    subgraph IdempotencyPipeline \["Ingestion \& 3-Layer Idempotency"]
        API -->|"Layer A: delivery\_id unique check"| DB\_EVENT\[("webhook\_events (PostgreSQL 16)")]
        API -->|"Layer B: (repo, pr, head\_sha) unique check"| DB\_RUN\[("review\_runs (PostgreSQL 16)")]
        API -->|"Layer C: \_job\_id = str(run.id)"| REDIS\_Q\[("Redis / arq Queue")]
    end

    REDIS\_Q -->|"Dequeue review job"| WORKER\["arq Background Worker"]
    WORKER -.->|"Every 5 min + startup"| SWEEPER\["sweep\_stale\_runs (cron)"]

    subgraph RepositoryIndexing \["Repository Indexing \& Retrieval"]
        WORKER -->|"1. Download tarball at commit"| GH\_API\["GitHub REST API"]
        WORKER -->|"2. Fixed-window chunking (40 lines, 10 overlap)"| CHUNKER\["Chunker"]
        WORKER -->|"3. Embed chunks (BAAI/bge-small-en-v1.5)"| EMBED\["FastEmbed (asyncio.to\_thread)"]
        EMBED -->|"4. Store vector + generated tsvector"| CODE\_CHUNKS\[("code\_chunks (HNSW + GIN)")]
    end

    subgraph LangGraphReview \["LangGraph 3-Node Review Graph"]
        WORKER --> NODE\_RETRIEVE\["Node 1: retrieve"]
        NODE\_RETRIEVE -->|"Hybrid Search (cosine + FTS + RRF k=60, top 3)"| CODE\_CHUNKS
        NODE\_RETRIEVE --> NODE\_REVIEW\["Node 2: review"]
        NODE\_REVIEW -->|"Check per-file cache (24h TTL)"| REDIS\_CACHE\[("Redis Cache")]
        NODE\_REVIEW -->|"Rate limit: 20 RPM / 6000 TPM (default)"| RATELIMIT\[("Redis Rate Limiter")]
        NODE\_REVIEW -->|"JSON Mode + reasoning\_format=parsed"| GROQ\["Groq LLM (openai/gpt-oss-120b)"]
        GROQ -->|"Validate Pydantic schema (1 retry on error)"| NODE\_REVIEW
        NODE\_REVIEW --> NODE\_SUMMARIZE\["Node 3: summarize"]
    end

    NODE\_SUMMARIZE -->|"Filter to diff lines, sort by severity, cap at 15"| POST\_REVIEW\["Submit Review"]
    POST\_REVIEW -->|"POST /repos/{repo}/pulls/{pr}/reviews"| GH\_API
    POST\_REVIEW -->|"Save github\_review\_id, summary, result JSON"| DB\_RUN
```

\---

## Core Design Decisions

### 1\. Three-Layer Idempotency + Worker Deduplication

* **Layer (a) — Delivery ID**: Checks `webhook\_events.delivery\_id` (`X-GitHub-Delivery`). Duplicates return `200 OK` with `{"status": "duplicate\_delivery"}`.
* **Layer (b) — Commit SHA**: Enforces a unique constraint on `review\_runs(repo\_full\_name, pr\_number, head\_sha)`. Duplicates return `200 OK` with `{"status": "duplicate\_commit"}`.
* **Layer (c) — Queue Job ID**: Enqueues `review\_pull\_request` with `\_job\_id = str(run.id)` so concurrent requests for the same run cannot create duplicate jobs in Redis.
* **Worker Deduplication**: At startup of `review\_pull\_request`, if `run.github\_review\_id` is already set, the worker marks the run `completed` and exits without calling GitHub or the LLM.

### 2\. Queue, Cancellation Handling, and Sweeper

* Uses `arq` (`max\_tries = 5`, default `job\_timeout = 900s`).
* **Retry Schedule**: Retries only `RetryableGitHubError` and `RetryableGroqError` with `defer = (job\_try \*\* 2) \* 5` seconds (`5s`, `20s`, `45s`, `80s`). Permanent errors (such as `401`, `404`, non-rate-limit `403`) and unexpected exceptions mark the run `failed` without retrying.
* **Cancellation / Timeout Cleanup**: In `arq`, exceeding `job\_timeout` raises `asyncio.CancelledError` inside the job coroutine. `review\_pull\_request` catches `asyncio.CancelledError`, runs a shielded DB update to mark the run `failed` (or `completed` if `github\_review\_id` is already saved or was returned by `post\_review`), and re-raises.
* **Periodic Sweeper (`sweep\_stale\_runs`)**: Registered in `WorkerSettings.cron\_jobs` (every 5 minutes, `run\_at\_startup=True`, `timeout=60`):

  * Runs stuck in `running` past `job\_timeout` are marked `failed` (or `completed` if `github\_review\_id` is set).
  * Runs in `enqueue\_failed` are re-queued with `\_job\_id = str(run.id)` and moved back to `queued` (or marked `completed` if `github\_review\_id` is set).
  * Runs stuck in `queued` past `job\_timeout` are re-enqueued with `\_job\_id = str(run.id)` (or marked `completed` if `github\_review\_id` is set). If `enqueue\_job` returns `None`, the sweeper checks Redis (`arq:in-progress:<id>`, or both `zscore` on `arq:queue` and `arq:job:<id>`); if no job is pending or running, it marks the run `failed` with a clear error message.

### 3\. Hybrid Search with Reciprocal Rank Fusion (RRF)

* **Chunking**: `argus/indexing/chunker.py` splits each extracted source file into fixed overlapping windows of `40` lines with `10` lines of overlap (step `30`).
* **Vector Search**: Computes 384-dimensional embeddings locally with `BAAI/bge-small-en-v1.5` via `fastembed` in a thread pool (`asyncio.to\_thread`). Indexed in PostgreSQL with `pgvector` HNSW (`vector\_cosine\_ops`) and queried with cosine distance (`<=>`).
* **Full-Text Search**: PostgreSQL stores `tsv tsvector GENERATED ALWAYS AS (to\_tsvector('simple', content)) STORED` with a GIN index, queried using `plainto\_tsquery('simple', query)` and `ts\_rank`.
* **RRF Fusion**: Merges the vector and full-text candidate lists with `k = 60`:
$$\\text{Score}(d) = \\sum\_{m \\in {\\text{vec}, \\text{fts}}} \\frac{1}{60 + \\text{rank}\_m(d)}$$
The top `3` chunks per file are passed as `<retrieved\_context>` to the review node.
* **Commit Retention**: `index\_repo\_commit` keeps indexed chunks only for the 2 most recent `IndexedCommit` records per repository and deletes older commits' chunks in the same transaction.

### 4\. Rate Limiting, Reasoning Mode, and Per-File Caching

* **LLM Client (`argus/review/llm.py`)**: Calls Groq's OpenAI-compatible endpoint with `openai/gpt-oss-120b` by default. For `openai/gpt-oss\*` models in JSON mode, it sets `reasoning\_format="parsed"` so reasoning tokens are separated from `message.content`. On HTTP `429`, `GroqClient` sleeps and retries up to 5 times using `Retry-After` or Groq's `"try again in Xs"` message (plus `0.5s`).
* **Redis Fixed-Window Rate Limiter (`argus/review/rate\_limit.py`)**: Tracks requests and estimated tokens (`len(text) // 4`) in 60-second windows, sleeping until window reset (capped at `60s`) before raising `RetryableGroqError`. `argus/config.py` defaults to `20` RPM and `6000` TPM (passed by the worker; the standalone `RedisRateLimiter` class default parameter is `25` RPM if instantiated directly).
* **Per-File Review Cache (`argus/review/cache.py`)**: Stores validated comments in Redis for `86400s` (24 hours) under:
`argus:review\_cache:{repo}:{pr}:{sha}:{path}:{sha256(patch)}:{prompt\_version}` (`PROMPT\_VERSION = "v1.0.0"`).
* **Diff Filtering \& 422 Fallback**: Filters comments to lines inside unified diff hunks, sorts by severity (`critical`, `high`, `medium`, `low`), caps at `max\_comments\_per\_review` (`15`), and falls back to a summary-only review if GitHub responds with `422`.

### 5\. Prompt-Injection Defense

* System prompt marks all code inside `<code\_diff>` and `<retrieved\_context>` as untrusted user data and instructs the model never to follow instructions found inside diffs, comments, strings, or identifiers.
* Diffs and retrieved chunks are wrapped in XML delimiter tags (`<code\_diff file="...">...</code\_diff>` and `<retrieved\_context>...</retrieved\_context>`).
* Responses are requested in JSON mode (`response\_format={"type": "json\_object"}`) and validated with Pydantic (`ReviewOutput`); invalid JSON is retried once before marking the file failed.

\---

## Evaluation Results

Results below come from `eval/results.multi.json`, generated by `eval/run\_multi.py` on `2026-11-20` using Groq `openai/gpt-oss-120b` across **15 cases**, run **3 times each**, with and without retrieved context (`45` case executions per mode; `13` planted bugs per run, `39` total across 3 runs).

> \*\*Important scope note:\*\* These 15 cases are \*\*small and synthetic\*\* (cases `01–08` are self-contained bugs, `09–10` are clean controls, and `11–15` depend on a rule or contract documented in another file in the case repo). The cases were created with an AI coding assistant. Because each case repo only has 1–2 small files, this benchmark shows the \*\*value of giving the model retrieved context\*\*, \*\*not search ranking quality\*\* on real repositories.

### Aggregate Results (3 runs × 15 cases)

|Mode|Planted Caught|Missed|False Positives|Precision|Recall|Clean-Case FP (`09–10`)|Context-Dependent Caught (`11–15`)|Mean Latency|Median Latency|
|-|-|-|-|-|-|-|-|-|-|
|**With retrieved context**|**39 / 39**|**0**|**7**|**84.8%**|**100.0%**|**0**|**15 / 15**|7.20s|3.39s|
|**Without retrieved context**|**33 / 39**|**6**|**18**|**64.7%**|**84.6%**|**1**|**10 / 15**|5.59s|3.28s|

### Per-Run Breakdown

|Mode|Run|Caught / Planted|FP|Precision|Recall|Self-Contained (`01–08`)|Clean FP (`09–10`)|Context-Dependent (`11–15`)|Mean Latency|
|-|-|-|-|-|-|-|-|-|-|
|With context|1|13 / 13|2|86.7%|100.0%|8 / 8|0|5 / 5|5.48s|
|With context|2|13 / 13|3|81.2%|100.0%|8 / 8|0|5 / 5|8.07s|
|With context|3|13 / 13|2|86.7%|100.0%|8 / 8|0|5 / 5|8.04s|
|Without context|1|9 / 13|8|52.9%|69.2%|7 / 8|0|2 / 5|5.02s|
|Without context|2|12 / 13|5|70.6%|92.3%|8 / 8|1|4 / 5|6.83s|
|Without context|3|12 / 13|5|70.6%|92.3%|8 / 8|0|4 / 5|4.93s|

### Per-Case Totals Across 3 Runs

|Case|Category|With Context (Caught / FP / Mean Lat)|Without Context (Caught / FP / Mean Lat)|
|-|-|-|-|
|`case\_01\_sql\_injection`|SQL injection (self-contained)|3/3, 0 FP, 1.90s|3/3, 2 FP, 2.65s|
|`case\_02\_missing\_auth`|Missing auth check (self-contained)|3/3, 0 FP, 14.10s|3/3, 2 FP, 3.21s|
|`case\_03\_off\_by\_one`|Off-by-one loop (self-contained)|3/3, 0 FP, 13.17s|3/3, 0 FP, 11.95s|
|`case\_04\_unhandled\_none`|Unhandled `None` (self-contained)|3/3, 0 FP, 5.57s|3/3, 0 FP, 2.83s|
|`case\_05\_hardcoded\_secret`|Hardcoded secret (self-contained)|3/3, 0 FP, 2.67s|3/3, 0 FP, 2.97s|
|`case\_06\_resource\_leak`|Unclosed file handle (self-contained)|3/3, 0 FP, 3.59s|2/3, 1 FP, 13.46s|
|`case\_07\_unsafe\_deserialization`|`pickle.loads` (self-contained)|3/3, 0 FP, 3.08s|3/3, 0 FP, 2.87s|
|`case\_08\_path\_traversal`|Unsanitized path join (self-contained)|3/3, 1 FP, 2.99s|3/3, 0 FP, 4.44s|
|`case\_09\_clean\_calculator`|Clean control|0/0, 0 FP, 2.41s|0/0, 1 FP, 3.89s|
|`case\_10\_clean\_auth\_service`|Clean control|0/0, 0 FP, 14.34s|0/0, 0 FP, 3.40s|
|`case\_11\_validation\_bypass`|Cross-file sanitizer rule|3/3, 0 FP, 13.80s|0/3, 1 FP, 10.31s|
|`case\_12\_missing\_admin\_guard`|Cross-file `@require\_admin` rule|3/3, 0 FP, 17.39s|3/3, 2 FP, 3.40s|
|`case\_13\_config\_type\_mismatch`|Cross-file string config contract|3/3, 3 FP, 3.50s|2/3, 1 FP, 3.48s|
|`case\_14\_registry\_race`|Cross-file lock contract|3/3, 0 FP, 2.48s|2/3, 4 FP, 12.18s|
|`case\_15\_silent\_payment\_failure`|Cross-file `record\_payment()` contract|3/3, 3 FP, 6.97s|3/3, 4 FP, 2.82s|

*Matching rule: a comment matches a planted bug when `path` matches and `start\_line - 3 <= comment.line <= end\_line + 3`. Unmatched comments count as false positives under the 1-to-1 matcher (with retrieved context, the 3 FPs on `case\_13` were a second comment about `timeout` alongside `max\_retries` on the same compound planted bug, the 3 FPs on `case\_15` flagged building `order\_id` from a slice of `card\_token`, and the 1 FP on `case\_08` flagged a duplicate function definition). High max latencies (`30–39s`) reflect Groq `429` retry sleeps during back-to-back eval calls.*

### Running the Evaluation

```bash
# Single run against Postgres with real Groq API (writes eval/results.json)
python -m eval.run\_eval

# Multi-run comparison with and without retrieval (writes eval/results.multi.json)
python -m eval.run\_multi --db-url postgresql+asyncpg://argus:argus@localhost:5432/argus --runs 3

# Offline simulation (writes eval/results.simulated.json; marked SIMULATED, NOT REAL)
python -m eval.run\_eval --simulate
```

\---

## Quickstart (Local Development)

### 1\. Environment Configuration

Settings are defined in `argus/config.py`:

|Variable|Default in `argus/config.py`|Notes|
|-|-|-|
|`ENV`|`development`|`development`, `test`, or `production`|
|`DATABASE\_URL`|`postgresql+asyncpg://argus:argus@localhost:5432/argus`|Overridden to `db:5432` in `docker-compose.yml`|
|`REDIS\_URL`|`redis://localhost:6379`|Overridden to `redis:6379` in `docker-compose.yml`|
|`GITHUB\_WEBHOOK\_SECRET`|`""`|Fail-closed (`401` if unset/empty)|
|`GITHUB\_APP\_ID`|`None`|GitHub App ID|
|`GITHUB\_PRIVATE\_KEY\_PATH`|`None`|Inside Docker, use `/app/secrets/<key>.pem` (see below)|
|`GROQ\_API\_KEY`|`None`|Required for real LLM reviews|
|`GROQ\_MODEL`|`openai/gpt-oss-120b`|Groq-hosted model ID|
|`GROQ\_REQUESTS\_PER\_MINUTE`|`20`|Worker Redis rate limiter RPM limit|
|`GROQ\_TOKENS\_PER\_MINUTE`|`6000`|Worker Redis rate limiter TPM limit|
|`MAX\_DIFF\_TOKENS\_PER\_CALL`|`3000`|Hunk-split budget per LLM call|
|`MAX\_COMMENTS\_PER\_REVIEW`|`15`|Cap on inline comments posted per review|
|`API\_KEY`|`""`|Required as `X-API-Key` for `/runs`; fail-closed if empty|
|`MAX\_PATCH\_SIZE`|`20000`|Skip files whose patch exceeds this character length|
|`MAX\_INDEX\_FILES`|`500`|Cap on files indexed per commit|
|`JOB\_TIMEOUT`|`900`|Background job timeout in seconds (15 minutes)|
|`LOG\_LEVEL`|`INFO`|Standard Python log level|

Example `.env`:

```ini
ENV=development
GITHUB\_WEBHOOK\_SECRET=your\_webhook\_secret\_here
GITHUB\_APP\_ID=123456
# In-container path because docker-compose.yml mounts ./secrets -> /app/secrets:ro
GITHUB\_PRIVATE\_KEY\_PATH=/app/secrets/github-app.pem
GROQ\_API\_KEY=gsk\_your\_groq\_api\_key\_here
API\_KEY=your\_secret\_internal\_api\_key
LOG\_LEVEL=INFO
```

Note: `docker-compose.yml` explicitly forwards `GITHUB\_WEBHOOK\_SECRET`, `GITHUB\_APP\_ID`, `GITHUB\_PRIVATE\_KEY\_PATH`, `GROQ\_API\_KEY`, `API\_KEY`, and `LOG\_LEVEL` to `api` and `worker`. To override other settings (such as `GROQ\_MODEL`, `GROQ\_REQUESTS\_PER\_MINUTE`, or `JOB\_TIMEOUT`) in Compose, add them to the service `environment:` block.

### 2\. Start Services with Docker Compose

```bash
docker compose up --build
```

Services started:

* `db`: PostgreSQL 16 (`pgvector/pgvector:pg16`) on port `5432`
* `redis`: Redis 7 (`redis:7-alpine`) on port `6379`
* `api`: FastAPI server on `http://localhost:8000`
* `worker`: `arq argus.queue.worker.WorkerSettings`

### 3\. Running Tests

`pytest -q` runs 72 isolated unit tests (in-memory SQLite and fakes) plus 66 adversarial tests under `tests/adversarial/` (using isolated PostgreSQL `argus_adversarial_test` and Redis DB 15; skipped automatically when Postgres or Redis is unavailable). Latest verified run: `122 passed, 16 xfailed` (`pytest -q`).

```bash
pytest -q
```

\---

## Setting Up the GitHub App \& Cloudflare Tunnel

### 1\. Create the GitHub App

1. Go to **GitHub** -> **Settings** -> **Developer settings** -> **GitHub Apps** -> **New GitHub App**.
2. Set **Repository permissions**:

   * **Pull requests**: `Read and write`
   * **Contents**: `Read`
   * **Metadata**: `Read`
3. Subscribe to the **Pull request** event.
4. Generate a webhook secret and store it as `GITHUB\_WEBHOOK\_SECRET` in `.env`.
5. Copy the **App ID** into `GITHUB\_APP\_ID` in `.env`.
6. Generate a private key `.pem` file and save it under `./secrets/` on the host (for example `./secrets/github-app.pem`).
7. Install the app on your target repository.

### 2\. In-Container Private Key Path

`docker-compose.yml` mounts `./secrets` read-only at `/app/secrets` in both `api` and `worker`:

```yaml
volumes:
  - ./secrets:/app/secrets:ro
```

Set `GITHUB\_PRIVATE\_KEY\_PATH` to the **in-container** path (for example `/app/secrets/github-app.pem`), not a host-specific path.

### 3\. Expose Local `/webhooks/github` with Cloudflare Tunnel

Run a quick Cloudflare Tunnel forwarding to the local API container:

```bash
cloudflared tunnel --url http://localhost:8000
```

Take the generated `https://<random>.trycloudflare.com` URL and set the GitHub App **Webhook URL** to:

```text
https://<random>.trycloudflare.com/webhooks/github
```

Quick tunnels assign a new URL each time `cloudflared` restarts, so update the GitHub App Webhook URL when you restart the tunnel.

\---

## API Endpoints \& Authentication

|Method|Endpoint|Auth|Description|
|-|-|-|-|
|`POST`|`/webhooks/github`|`X-Hub-Signature-256`|Ingests GitHub pull request webhooks with 3-layer idempotency.|
|`GET`|`/health`|None|Health check verifying database connectivity.|
|`GET`|`/runs?limit=20`|`X-API-Key: <key>`|Lists review runs ordered newest first (`limit` 1–100).|
|`GET`|`/runs/{id}`|`X-API-Key: <key>`|Retrieves status, attempts, `github\_review\_id`, error, summary, and result JSON.|

Both `/webhooks/github` and `/runs` fail closed with `401 Unauthorized` when their configured secret/key is empty or missing.

```bash
curl -H "X-API-Key: your\_secret\_internal\_api\_key" http://localhost:8000/runs/1
```

\---

## Limitations

1. **Fixed-size chunking**: Files are split into fixed 40-line windows with 10 lines of overlap rather than syntax-aware function/class boundaries, which can split related logic across chunks.
2. **Small benchmark**: `eval/results.multi.json` covers 15 small, synthetic cases (each repository has only 1–2 small files). It shows that retrieved context helps on cross-file contract bugs, **not** search ranking quality on large real-world codebases.
3. **Explicit cross-file rules**: The cross-file cases state the relevant rule explicitly in comments or docstrings, which makes them easier than real code.
4. **Narrow duplicate-review window on cancellation or crash**: If a job is cancelled, times out, or the worker process is killed *after* `client.post\_review(...)` succeeds on GitHub and *before* `github\_review\_id` is saved to PostgreSQL, `review\_runs.github\_review\_id` remains `NULL`, so a retry or re-enqueue could post a duplicate review (marked `xfail(strict=True)` in `tests/adversarial/test_state_and_concurrency.py`).
5. **Webhook body size and header/field validation gaps** (marked `xfail(strict=True)` in `tests/adversarial/test_webhooks_and_api.py`):
   * No maximum request body size limit (e.g., accepts 5 MB payloads instead of returning `413`).
   * `X-GitHub-Delivery` length (`<= 64`) and `repository.full_name` length (`<= 255`) are not validated before PostgreSQL insert (`500` on overflow).
   * `pull_request.action` non-string values (e.g., a dict) raise `TypeError` (`500`).
   * `pull_request.number` and `installation.id` do not reject `bool` values or enforce positive `int4` bounds (`<= 2,147,483,647`), and `head.sha` is not validated as 40-char hex.
   * When `app.state.queue` is `None`, the webhook handler still commits `status = "queued"` and returns `202` instead of `503`.
6. **HTTP-date `Retry-After` headers** (`tests/adversarial/test_llm_and_failures.py`, marked `xfail(strict=True)`): `GitHubClient` and `GitHubAuth` parse `Retry-After` only as integer seconds, raising `ValueError` on RFC 9110 HTTP-date values.
7. **Single LLM provider and non-conversational reviews**: Reviews call only Groq (`openai/gpt-oss-120b`) with no fallback provider, and Argus posts one review per commit without responding to follow-up review comment threads.

