# Stage 3 Notes: GitHub App Integration & Diff Processing

## Interview-Style Explanations & Architecture Decisions

### 1. Why a GitHub App Instead of a Personal Access Token (PAT)?
Using a Personal Access Token (PAT) for backend automations is an anti-pattern in production environments:
- **Security & Least Privilege**: A PAT carries the full permissions of an individual user across all their repositories. If a PAT leaks, the entire account is compromised. A GitHub App only has access to repositories where an organization owner explicitly installs it, with granular permissions (e.g., Pull Requests: Read & Write; Contents: Read).
- **Independent Bot Identity**: Reviews and comments are published under `Argus [bot]` with a dedicated bot avatar and verified badge, rather than pretending to be an individual human engineer.
- **Enterprise Rate Limits**: A user PAT shares a global pool of 5,000 requests/hour across all repositories. GitHub Apps scale rate limits per installation (5,000 requests/hr base, scaling up to 12,500/hr for larger organizations), preventing noisy-neighbor bottlenecks.
- **Ephemeral Credentials**: PATs are static strings that often live forever. GitHub Apps use asymmetric cryptography (RS256) to exchange a signed JWT for temporary 1-hour installation tokens. If a token is compromised in memory, it automatically invalidates within minutes.

---

### 2. How the JWT-to-Installation-Token Flow Works

```
+--------------------+                     +-------------------------+
|    Argus Worker    |                     |       GitHub API        |
+---------+----------+                     +------------+------------+
          |                                             |
          | 1. Sign RS256 JWT using private key (.pem)  |
          |    (iss=app_id, exp=9m, iat=-60s)           |
          |                                             |
          | 2. POST /app/installations/{id}/access_tokens
          |    Header: Authorization: Bearer <JWT>      |
          +-------------------------------------------->|
          |                                             |
          | 3. Returns installation access token (ghs_) |
          |    with 1-hour expiration timestamp         |
          |<--------------------------------------------+
          |                                             |
          | 4. Cache in memory until (expiry - 5 mins)  |
          |                                             |
```

1. **JWT Construction**: The App signs a payload using its RSA private key:
   $$\text{iat} = \text{now} - 60\text{s (clock skew buffer)}, \quad \text{exp} = \text{now} + 9\text{m}, \quad \text{iss} = \text{app\_id}$$
2. **Token Exchange**: GitHub validates the JWT against the App's registered public key and mints a short-lived installation access token (`ghs_...`).
3. **Proactive In-Memory Caching**: Argus stores the token in memory (`dict[installation_id, (token, expires_at)]`). To prevent edge-of-expiry race conditions during long-running tasks, Argus refreshes the token whenever `now >= expires_at - 5 minutes`.

---

### 3. Why Review Comments Must Map to Diff Lines (and the 422 Fallback)
- **GitHub Diff Restriction**: GitHub's `POST /repos/{repo}/pulls/{number}/reviews` endpoint does not allow line comments on arbitrary lines in a repository file. Comments on `side="RIGHT"` **must** land strictly on lines that appear within the unified diff hunks (either added `+` lines or context ` ` lines).
- **The 422 Validation Error**: If an AI model outputs feedback referencing line 350 when only lines 12–28 were modified, GitHub rejects the entire review with `HTTP 422 Unprocessable Entity` ("Validation Failed").
- **Argus Line Parser**: `parse_diff_commentable_lines` parses hunk headers (`@@ -old,c +new,c @@`) and tracks line progression to build an exact set of valid commentable line numbers in the new file.
- **Defensive 422 Fallback**: If an unexpected diff mismatch occurs and GitHub returns HTTP 422, Argus catches the 422 and immediately retries the request with the overall review summary alone (dropping inline comments). This guarantees review feedback is never lost due to an invalid line number.

---

### 4. Database Schema Update Reminder
> [!IMPORTANT]
> Stage 3 adds the `github_review_id` column to `review_runs` for retry deduplication. Because Argus intentionally omits Alembic migrations, reset your development PostgreSQL volume when running Docker Compose:
> ```bash
> docker compose down -v
> docker compose up --build
> ```
