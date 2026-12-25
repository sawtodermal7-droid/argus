# Stage 4 Notes: Repository Indexing & Hybrid Retrieval

## Plain-Language Interview Explanations & Technical Decisions

---

### 1. What Are Embeddings?
An **embedding** is a translation of human-readable text into a list of floating-point numbers (a high-dimensional vector) where geometric proximity reflects semantic meaning:
- For our model (`BAAI/bge-small-en-v1.5`), each chunk of code is translated into a **384-dimensional dense vector**.
- Texts that represent similar concepts will point in roughly the same direction in vector space. We measure this similarity using **cosine distance**:
  $$\text{cosine\_distance}(u, v) = 1 - \frac{u \cdot v}{\|u\| \|v\|}$$
- **Example in Code Review**: If a developer writes a comment asking *"How do we check if a token has expired?"*, vector search can match a Python function named `is_session_stale()` or `validate_jwt_timestamp()`, even though they share zero identical keywords.

---

### 2. Why Hybrid Search Beats Either Method Alone
Neither dense vector retrieval nor sparse keyword search is sufficient for codebases on its own:

| Retrieval Method | Core Strengths | Critical Weaknesses |
|---|---|---|
| **Vector Search (Dense)** | Understands intent, synonyms, and high-level architectural patterns. | Blind to exact variable names, short symbols, error codes, and unique identifiers (`user_uuid_v2`). |
| **Full-Text Search (Sparse / BM25 / tsvector)** | Exact token and symbol matching. Nails specific function names and compiler error codes. | Brittle to phrasing differences and synonyms; fails if the query words don't appear verbatim in the file. |

**Why Hybrid Wins**:
Code review requires **both**:
- When investigating a diff, we need the exact definitions of modified functions (**sparse keyword matching**).
- We also need surrounding architectural context, utility helpers, and similar patterns (**dense vector retrieval**).
- Combining both yields high **precision** (exact symbol hits) and high **recall** (conceptual context).

---

### 3. What Reciprocal Rank Fusion (RRF) Does and Why It Needs No Score Tuning
When merging vector search with full-text search, a major engineering challenge arises: **their raw scores live on incompatible scales**:
- Cosine distance ranges from `0.0` (identical) to `2.0` (opposite).
- Postgres `ts_rank` produces unbounded positive floats depending on document length and term frequency.

#### The Fragility of Weighted Sums
If you attempt a linear blend:
$$\text{Score} = \alpha \cdot \text{VectorScore} + (1 - \alpha) \cdot \text{BM25Score}$$
You must manually tune $\alpha$. What works for Python files often breaks for SQL schemas or Markdown docs.

#### The RRF Solution
RRF completely ignores raw score magnitudes and looks only at **rank order** ($1\text{st}, 2\text{nd}, 3\text{rd}\dots$):
$$\text{RRF Score}(d) = \sum_{m \in M} \frac{1}{k + r_m(d)}$$
- $r_m(d)$ is the 1-based rank of item $d$ in system $m$.
- $k$ is a smoothing constant (standard literature value is $60$).
- **Why it works**:
  - If a code chunk ranks #1 in vector search and #1 in keyword search, its score compounds:
    $$\frac{1}{60 + 1} + \frac{1}{60 + 1} \approx 0.0328$$
  - If a chunk ranks #1 in keyword search but #50 in vector search:
    $$\frac{1}{60 + 1} + \frac{1}{60 + 50} \approx 0.0164 + 0.0091 = 0.0255$$
  - Items that achieve consensus across both retrieval systems naturally float to the top without calibrating score weights.

---

### 4. The Limits of Fixed-Size Chunking (and Why We Chose It)
In Stage 4, we use a sliding window of **40 lines with 10 lines of overlap**:

#### Limitations:
- **Syntax Blindness**: A 40-line boundary can slice cleanly through the middle of a method or if-statement, separating a function's signature from its return statement.
- **Lost Enclosure Context**: A slice in the middle of a class doesn't know what class it belongs to without surrounding lines.
- *Modern alternative*: AST-based chunking (e.g., Tree-sitter) splits code cleanly along function and class definitions.

#### Why We Intentionally Chose Sliding Windows:
- **Universal Multi-Language Support**: Works instantly across all 20+ programming languages supported by Argus without compiling language-specific C bindings.
- **Overlap Protection**: The 10-line overlap ensures that tokens and function signatures near boundaries appear in both adjacent chunks, preventing edge-case context loss.
- **Deterministic & Fast**: Runs in pure Python in milliseconds per file without external native dependencies.

---

### 5. Database Schema Reset Reminder
> [!IMPORTANT]
> Stage 4 adds the `code_chunks` table with pgvector and full-text indexes. If running with Docker Compose, reset your PostgreSQL volume to create the new tables cleanly:
> ```bash
> docker compose down -v
> docker compose up --build
> ```
