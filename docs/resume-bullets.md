# Argus: Resume Bullet Points

Here are 4 tailored, high-impact resume bullets highlighting systems engineering, RAG architecture, LLM orchestration, and evaluation benchmarks. Placeholders (`[X]`) indicate metrics to customize based on your benchmark and deployment numbers.

---

### Option 1: Full-Stack / Backend Engineering Focus

* **Architected an asynchronous GitHub PR review system** with FastAPI, PostgreSQL 16 (`pgvector`), Redis, and `arq`, designing a 3-layer idempotency pipeline (delivery ID, commit SHA, queue job ID) that prevented duplicate executions and supported exponential-backoff retries up to 5 attempts across temporary network failures.
* **Engineered a hybrid code search engine** combining 384-dimensional dense embeddings (`bge-small-en-v1.5`) with PostgreSQL full-text search fused via Reciprocal Rank Fusion (RRF, $k=60$), achieving `[X]ms` retrieval latency and a 2-commit retention policy that pruned stale chunks by `[X]%`.
* **Developed a 3-node LangGraph review pipeline** powered by Groq (`llama-3.3-70b-versatile`), enforcing Pydantic JSON validation with automatic single-retry correction, XML boundary prompt-injection defenses, and a 24-hour per-file Redis cache that reduced redundant LLM token spend by `[X]%` on retries.
* **Designed a 10-case ground-truth evaluation benchmark** covering OWASP Top 10 vulnerabilities (SQLi, broken auth, path traversal) and clean PRs, demonstrating `[X]%` bug recall, `[X]%` precision, and `[X]s` average review latency, verified by a 57-test automated test suite.

---

### Option 2: AI / Machine Learning Systems Focus

* **Built an agentic code review platform (Argus)** using LangGraph, FastAPI, and Groq LPUs (`llama-3.3-70b-versatile`), delivering production-grade AST/line-targeted inline PR comments with average review latency of `[X]s` (`[X]x` faster than traditional multi-turn LLM agent pipelines).
* **Implemented hybrid semantic code retrieval** in PostgreSQL using `pgvector` HNSW cosine similarity and GIN-indexed `tsvector` full-text search with Reciprocal Rank Fusion ($k=60$), delivering top-3 relevant context chunks to the LLM within `[X]ms`.
* **Hardened LLM infrastructure against prompt injections and API quotas** by introducing fixed-window token/request rate limiters (25 RPM / 6,000 TPM) with automated backoff sleeping, delimiter-scoped prompt sanitization, and structured JSON output guarantees.
* **Established quantitative code review evaluation benchmarks** measuring precision, recall, and false-positive rates across 10 planted vulnerability test cases, achieving `[X]%` precision and zero hallucinations on clean control cases.

---

### Key Numbers to Plug In:
- `[X]ms` retrieval latency: measured from local PostgreSQL HNSW + GIN queries.
- `[X]%` storage reduction: measured via the 2-commit retention policy pruning old commits.
- `[X]%` token spend reduction: measured on retried PRs via the 24-hour per-file Redis cache.
- `[X]s` average review latency: measured per case based on real Groq LPU inference.
- `[X]%` recall and precision: measured on the 10 ground-truth benchmark cases from real evaluation runs.
- Test suite runtime: measured from `pytest -v` (zero external dependencies).
