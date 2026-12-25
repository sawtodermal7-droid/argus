"""Stage 6 Benchmark Evaluation Runner.

Runs the Argus review pipeline against test cases in eval/cases/,
matches detected issues against deliberately planted bugs, calculates
precision/recall/latency metrics, and outputs results.

Rules:
1. Without a valid GROQ_API_KEY, refuses to run or produce eval/results.json
   unless --simulate is explicitly passed.
2. In --simulate mode, writes to eval/results.simulated.json and labels all
   tables and outputs as 'SIMULATED, NOT REAL'.
"""

import argparse
import asyncio
import hashlib
import io
import json
import logging
import os
import re
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Optional

from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine, async_sessionmaker

from argus.config import get_settings
from argus.db.models import Base
from argus.db.session import create_engine_and_sessionmaker
from argus.indexing.embeddings import FastEmbedEmbedder, FakeEmbedder, Embedder
from argus.indexing.indexer import index_repo_commit
from argus.review.graph import review_diff
from argus.review.llm import FakeGroqClient, GroqClient, LLMClient
from argus.review.rate_limit import FakeRateLimiter, RateLimiter

logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
logger = logging.getLogger("eval_runner")


class EvalGitHubClient:
    """Mock GitHub client supplying in-memory snapshot tarball for indexing."""

    def __init__(self, tarball: bytes) -> None:
        self.tarball = tarball

    async def download_repo_archive(self, repo: str, ref: str) -> bytes:
        return self.tarball


class SleepRateLimiter:
    """Token and request rate limiter that sleeps between API calls to stay within limits."""

    def __init__(
        self,
        max_requests_per_minute: int = 20,
        max_tokens_per_minute: int = 6000,
    ) -> None:
        self.max_requests_per_minute = max_requests_per_minute
        self.max_tokens_per_minute = max_tokens_per_minute
        self.min_interval = 60.0 / max(1, max_requests_per_minute)
        self.history: list[tuple[float, int]] = []
        self.last_call_time = 0.0

    async def acquire(self, estimated_tokens: int) -> None:
        while True:
            now = time.time()
            # Enforce minimum interval between calls
            elapsed = now - self.last_call_time
            if elapsed < self.min_interval:
                await asyncio.sleep(self.min_interval - elapsed)
                now = time.time()

            # Prune calls older than 60 seconds
            self.history = [(t, tok) for t, tok in self.history if now - t < 60.0]
            current_tokens = sum(tok for _, tok in self.history)
            current_requests = len(self.history)

            # Check TPM limit
            if (current_tokens + estimated_tokens) > self.max_tokens_per_minute:
                oldest_time = self.history[0][0] if self.history else now
                wait_time = max(1.0, 60.0 - (now - oldest_time) + 0.5)
                await asyncio.sleep(wait_time)
                continue

            # Check RPM limit
            if current_requests >= self.max_requests_per_minute:
                oldest_time = self.history[0][0] if self.history else now
                wait_time = max(0.5, 60.0 - (now - oldest_time) + 0.1)
                await asyncio.sleep(wait_time)
                continue

            self.history.append((time.time(), estimated_tokens))
            self.last_call_time = time.time()
            break


class SimulatedBenchmarkLLM:
    """Simulated LLM client for offline benchmark verification.

    Analyzes diff content against vulnerability patterns and returns compliant
    structured JSON, accurately testing the review graph, Pydantic validation,
    diff line filtering, and evaluation metrics without an external Groq API key.
    Always clearly labeled as SIMULATED, NOT REAL.
    """

    def __init__(self, model: str = "openai/gpt-oss-120b (SIMULATED, NOT REAL)") -> None:
        self.model = model

    async def chat_completion(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.1,
        json_mode: bool = True,
    ) -> str:
        # Small latency simulation
        await asyncio.sleep(0.08)

        user_content = ""
        for m in messages:
            if m.get("role") == "user":
                user_content += m.get("content", "")

        comments: list[dict[str, Any]] = []

        if "SELECT" in user_content and "f\"SELECT" in user_content:
            comments.append({
                "path": "app/db.py",
                "line": 25,
                "severity": "critical",
                "message": "SQL injection vulnerability: unsanitized user query formatted directly into raw SQL statement.",
            })
        elif "delete_user" in user_content and "db_delete_user" in user_content:
            comments.append({
                "path": "app/routes.py",
                "line": 18,
                "severity": "high",
                "message": "Missing authorization check: administrative deletion endpoint does not verify caller permissions or ownership.",
            })
        elif "range(len(items) + 1)" in user_content:
            comments.append({
                "path": "app/pagination.py",
                "line": 15,
                "severity": "high",
                "message": "Off-by-one loop index: range(len(items) + 1) accesses items[len(items)] causing IndexError.",
            })
        elif "find_user(user_id)" in user_content and "recipient = user.email" in user_content:
            comments.append({
                "path": "app/services.py",
                "line": 23,
                "severity": "high",
                "message": "Unhandled None: find_user returns Optional[User]; accessing user.email without checking for None raises AttributeError.",
            })
        elif "STRIPE_SECRET_KEY" in user_content and "sk_live_" in user_content:
            comments.append({
                "path": "app/payment.py",
                "line": 7,
                "severity": "critical",
                "message": "Hardcoded secret: live Stripe API secret key committed directly in source code instead of environment variables.",
            })
        elif "f = open(filepath" in user_content:
            comments.append({
                "path": "app/exporter.py",
                "line": 13,
                "severity": "medium",
                "message": "Resource leak: file descriptor opened without context manager or try/finally closure.",
            })
        elif "pickle.loads" in user_content:
            comments.append({
                "path": "app/session.py",
                "line": 14,
                "severity": "critical",
                "message": "Unsafe deserialization: pickle.loads on untrusted payload allows remote arbitrary code execution.",
            })
        elif "os.path.join(STORAGE_DIR, filename)" in user_content:
            comments.append({
                "path": "app/files.py",
                "line": 14,
                "severity": "high",
                "message": "Path traversal vulnerability: user-controlled filename joined directly into file path allowing directory traversal escape.",
            })

        return json.dumps({"comments": comments})


def parse_unified_patch(patch_text: str) -> list[dict[str, str]]:
    """Parse unified diff text into a list of file diff dicts with 'filename' and 'patch'."""
    files: list[dict[str, str]] = []
    blocks = re.split(r"(?=(?:^diff --git |^--- a/))", patch_text, flags=re.MULTILINE)
    for block in blocks:
        block = block.strip()
        if not block:
            continue
        match = re.search(r"^\+\+\+ b/(.*?)$", block, flags=re.MULTILINE)
        if match:
            filename = match.group(1).strip()
            hunk_start = block.find("@@")
            hunk_content = block[hunk_start:] if hunk_start != -1 else block
            files.append({"filename": filename, "patch": hunk_content})
    return files


def build_tarball_bytes(repo_dir: Path) -> bytes:
    """Pack repo snapshot directory into gzipped tarball archive matching GitHub structure."""
    bio = io.BytesIO()
    with tarfile.open(fileobj=bio, mode="w:gz") as tar:
        for file_path in repo_dir.rglob("*"):
            if file_path.is_file():
                rel_path = file_path.relative_to(repo_dir).as_posix()
                archive_name = f"snapshot/{rel_path}"
                tar.add(str(file_path), arcname=archive_name)
    return bio.getvalue()


def match_comments_to_planted(
    comments: list[dict[str, Any]],
    planted_bugs: list[dict[str, Any]],
) -> tuple[int, int, int, list[dict[str, Any]]]:
    """Match review comments to planted bugs.

    Rule: same file and comment line within 3 lines of planted range
    (start_line - 3 <= line <= end_line + 3).

    Returns:
        (caught, missed, false_positives, matches)
    """
    caught = 0
    matched_comment_indices: set[int] = set()
    matched_planted_indices: set[int] = set()
    matches: list[dict[str, Any]] = []

    for p_idx, planted in enumerate(planted_bugs):
        p_path = planted.get("path", "").lstrip("./")
        p_start = planted.get("start_line", 0)
        p_end = planted.get("end_line", 0)

        for c_idx, comment in enumerate(comments):
            if c_idx in matched_comment_indices:
                continue

            c_path = comment.get("path", "").lstrip("./")
            c_line = comment.get("line", 0)

            if c_path == p_path and (p_start - 3 <= c_line <= p_end + 3):
                matched_comment_indices.add(c_idx)
                matched_planted_indices.add(p_idx)
                caught += 1
                matches.append({
                    "planted": planted,
                    "comment": comment,
                })
                break

    missed = len(planted_bugs) - len(matched_planted_indices)
    false_positives = len(comments) - len(matched_comment_indices)

    return caught, missed, false_positives, matches


async def evaluate_case(
    case_dir: Path,
    session: Optional[AsyncSession],
    embedder: Embedder,
    llm: LLMClient,
    rate_limiter: RateLimiter,
) -> dict[str, Any]:
    """Execute evaluation for a single benchmark case."""
    case_name = case_dir.name
    diff_file = case_dir / "diff.patch"
    expected_file = case_dir / "expected.json"
    repo_dir = case_dir / "repo"

    if not diff_file.exists() or not expected_file.exists():
        raise FileNotFoundError(f"Missing diff.patch or expected.json in {case_dir}")

    patch_text = diff_file.read_text(encoding="utf-8")
    expected_data: list[dict[str, Any]] = json.loads(
        expected_file.read_text(encoding="utf-8")
    )
    files = parse_unified_patch(patch_text)

    fake_repo = f"eval/{case_name}"
    fake_sha = hashlib.sha1(case_name.encode()).hexdigest()

    # Index snapshot into DB if session is available and repo directory exists
    if session is not None and repo_dir.exists():
        try:
            tarball_bytes = build_tarball_bytes(repo_dir)
            fake_github = EvalGitHubClient(tarball_bytes)
            await index_repo_commit(
                repo=fake_repo,
                commit_sha=fake_sha,
                session=session,
                github_client=fake_github,  # type: ignore[arg-type]
                embedder=embedder,
            )
        except Exception as exc:
            logger.warning("Could not index %s into DB: %s", case_name, exc)

    # Execute review_diff
    start_time = time.perf_counter()
    review_output = await review_diff(
        files=files,
        repo=fake_repo,
        commit_sha=fake_sha,
        session=session,
        embedder=embedder,
        llm=llm,
        rate_limiter=rate_limiter,
    )
    latency = time.perf_counter() - start_time

    comments = review_output.get("comments", [])
    caught, missed, fp, matches = match_comments_to_planted(comments, expected_data)

    total_planted = len(expected_data)
    precision = (
        round(caught / (caught + fp), 4)
        if (caught + fp) > 0
        else (1.0 if total_planted == 0 else 0.0)
    )
    recall = (
        round(caught / total_planted, 4)
        if total_planted > 0
        else (1.0 if fp == 0 else 0.0)
    )

    return {
        "case": case_name,
        "total_planted": total_planted,
        "caught": caught,
        "missed": missed,
        "false_positives": fp,
        "precision": precision,
        "recall": recall,
        "latency_sec": round(latency, 2),
        "comments": comments,
        "summary": review_output.get("summary", ""),
        "matches": matches,
    }


async def main() -> None:
    parser = argparse.ArgumentParser(description="Argus Stage 6 Evaluation Benchmark Runner")
    parser.add_argument("--cases-dir", default="eval/cases", help="Path to evaluation cases folder")
    parser.add_argument(
        "--output",
        default=None,
        help="Path to output JSON file (defaults to eval/results.json, or eval/results.simulated.json in --simulate mode)",
    )
    parser.add_argument("--db-url", default=None, help="Database connection URL (PostgreSQL)")
    parser.add_argument("--api-key", default=None, help="Groq API Key (overrides GROQ_API_KEY env)")
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="Run in offline simulation mode without real Groq API key (writes to eval/results.simulated.json)",
    )
    parser.add_argument("--delay", type=float, default=0.2, help="Sleep delay between cases in seconds")
    parser.add_argument(
        "--no-retrieval",
        action="store_true",
        dest="no_retrieval",
        help="Disable vector/full-text retrieval even if a DB is available; session=None is passed to every case.",
    )
    args = parser.parse_args()

    settings = get_settings()

    # Determine whether a valid Groq API key is present
    if args.api_key:
        groq_key = args.api_key
    elif "GROQ_API_KEY" in os.environ:
        groq_key = os.environ["GROQ_API_KEY"]
    else:
        groq_key = settings.groq_api_key or ""
    has_real_key = bool(
        groq_key
        and not groq_key.startswith("gsk_your")
        and not groq_key.startswith("gsk_fake")
        and groq_key.strip()
    )

    # RULE 1: Refuse to produce results.json without GROQ_API_KEY unless --simulate is passed
    if not has_real_key and not args.simulate:
        print("\n" + "=" * 70)
        print("ERROR: GROQ_API_KEY is not configured or is a placeholder.")
        print("=" * 70)
        print("Argus refuses to produce results.json without real LLM credentials.")
        print("Real evaluation requires a live Groq API key (console.groq.com).")
        print("\nTo run an offline benchmark simulation instead, pass the --simulate flag:")
        print("    python -m eval.run_eval --simulate")
        print("This will output to 'eval/results.simulated.json' and mark all tables")
        print("as 'SIMULATED, NOT REAL'.")
        print("=" * 70 + "\n")
        sys.exit(1)

    is_simulated = args.simulate or not has_real_key
    if is_simulated:
        default_output = "eval/results.simulated.json"
    else:
        default_output = "eval/results.json"

    output_path = Path(args.output or default_output)

    cases_dir = Path(args.cases_dir)
    if not cases_dir.exists():
        print(f"Error: cases directory not found at {cases_dir}")
        sys.exit(1)

    case_dirs = sorted([p for p in cases_dir.iterdir() if p.is_dir()])
    if not case_dirs:
        print(f"Error: no case subdirectories found in {cases_dir}")
        sys.exit(1)

    print(f"Loaded {len(case_dirs)} benchmark cases from {cases_dir}")

    # Set up database session
    db_url = args.db_url or settings.database_url
    engine = None
    sessionmaker = None
    session = None

    if args.no_retrieval:
        print("Retrieval disabled via --no-retrieval flag; skipping DB connection and hybrid index.")
    else:
        try:
            engine, sessionmaker = create_engine_and_sessionmaker(db_url)
            # Test connection
            async with engine.begin() as conn:
                await conn.run_sync(Base.metadata.create_all)
            session = sessionmaker()
            print(f"Connected to database at {db_url.split('@')[-1] if '@' in db_url else db_url}")
        except Exception as exc:
            print(f"Notice: Primary database unavailable ({exc}). Falling back to SQLite for hybrid index.")
            try:
                sqlite_url = "sqlite+aiosqlite:///eval/eval_index.db"
                engine, sessionmaker = create_engine_and_sessionmaker(sqlite_url)
                async with engine.begin() as conn:
                    await conn.run_sync(Base.metadata.create_all)
                session = sessionmaker()
                print(f"Using SQLite hybrid index at {sqlite_url}")
            except Exception as sql_exc:
                print(f"Notice: SQLite fallback failed ({sql_exc}). Proceeding without repository hybrid index.")
                session = None

    # Set up LLM and Embedder
    if not is_simulated:
        llm = GroqClient(api_key=groq_key, model=settings.groq_model)  # type: ignore[arg-type]
        embedder = FastEmbedEmbedder()
        rate_limiter = SleepRateLimiter(
            max_requests_per_minute=settings.groq_requests_per_minute,
            max_tokens_per_minute=settings.groq_tokens_per_minute,
        )
        print(f"Using live Groq model: {settings.groq_model}")
    else:
        llm = SimulatedBenchmarkLLM()
        embedder = FakeEmbedder()
        rate_limiter = FakeRateLimiter()
        print("\n*** RUNNING IN SIMULATION MODE (SIMULATED, NOT REAL) ***")
        print("Output will be saved to: " + str(output_path) + "\n")

    case_results: list[dict[str, Any]] = []

    for i, case_path in enumerate(case_dirs, 1):
        prefix = "[SIMULATED] " if is_simulated else ""
        print(f"{prefix}[{i}/{len(case_dirs)}] Evaluating {case_path.name}...", end=" ", flush=True)
        try:
            res = await evaluate_case(
                case_dir=case_path,
                session=session,
                embedder=embedder,
                llm=llm,
                rate_limiter=rate_limiter,
            )
            case_results.append(res)
            print(
                f"Done ({res['latency_sec']}s) -> "
                f"Planted: {res['total_planted']}, Caught: {res['caught']}, FP: {res['false_positives']}"
            )
        except Exception as exc:
            print(f"FAILED: {exc}")
            logger.exception("Failed on case %s", case_path.name)

        if args.delay > 0 and i < len(case_dirs):
            await asyncio.sleep(args.delay)

    # Compute aggregate metrics
    total_cases = len(case_results)
    total_planted = sum(r["total_planted"] for r in case_results)
    total_caught = sum(r["caught"] for r in case_results)
    total_missed = sum(r["missed"] for r in case_results)
    total_fp = sum(r["false_positives"] for r in case_results)
    avg_latency = (
        round(sum(r["latency_sec"] for r in case_results) / total_cases, 2)
        if total_cases > 0
        else 0.0
    )
    overall_precision = (
        round(total_caught / (total_caught + total_fp), 4)
        if (total_caught + total_fp) > 0
        else 0.0
    )
    overall_recall = (
        round(total_caught / total_planted, 4)
        if total_planted > 0
        else 0.0
    )

    final_report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "eval_date": time.strftime("%Y-%m-%d", time.gmtime()),
        "is_simulated": is_simulated,
        "retrieval_enabled": not args.no_retrieval,
        "disclaimer": "SIMULATED, NOT REAL" if is_simulated else "REAL RUN",
        "model": getattr(llm, "model", "simulated-groq"),
        "total_cases": total_cases,
        "total_planted_bugs": total_planted,
        "total_caught": total_caught,
        "total_missed": total_missed,
        "total_false_positives": total_fp,
        "overall_precision": overall_precision,
        "overall_recall": overall_recall,
        "avg_latency_sec": avg_latency,
        "cases": case_results,
    }

    # Save output JSON
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(final_report, indent=2), encoding="utf-8")
    print(f"\nSaved evaluation metrics to {output_path}")

    # Print Markdown Summary Table
    if is_simulated:
        print("\n" + "=" * 70)
        print("SIMULATED, NOT REAL — OFFLINE HEURISTIC SIMULATION RESULTS")
        print("=" * 70)
        print("\n### Evaluation Results Table (SIMULATED, NOT REAL)\n")
        print("> [!WARNING]")
        print("> **SIMULATED, NOT REAL**: The numbers below were generated by an offline")
        print("> heuristic simulation, not a real LLM run. Do not use these numbers as real metrics.\n")
        print("| Case | Planted | Caught | Missed | FP | Precision | Recall | Latency | Status |")
        print("|---|---|---|---|---|---|---|---|---|")
        for r in case_results:
            print(
                f"| `{r['case']}` | {r['total_planted']} | {r['caught']} | {r['missed']} | "
                f"{r['false_positives']} | {r['precision']:.2f} | {r['recall']:.2f} | {r['latency_sec']}s | SIMULATED, NOT REAL |"
            )
        print("|---|---|---|---|---|---|---|---|---|")
        print(
            f"| **OVERALL (SIMULATED, NOT REAL)** | **{total_planted}** | **{total_caught}** | **{total_missed}** | "
            f"**{total_fp}** | **{overall_precision:.2f}** | **{overall_recall:.2f}** | **{avg_latency}s** | **SIMULATED, NOT REAL** |"
        )
        print("\n" + "=" * 70)
        print("SIMULATED, NOT REAL: Run with a valid GROQ_API_KEY to produce real results.json")
        print("=" * 70 + "\n")
    else:
        print("\n### Evaluation Results Table (REAL RUN)\n")
        print("| Case | Planted | Caught | Missed | FP | Precision | Recall | Latency |")
        print("|---|---|---|---|---|---|---|---|")
        for r in case_results:
            print(
                f"| `{r['case']}` | {r['total_planted']} | {r['caught']} | {r['missed']} | "
                f"{r['false_positives']} | {r['precision']:.2f} | {r['recall']:.2f} | {r['latency_sec']}s |"
            )
        print("|---|---|---|---|---|---|---|---|")
        print(
            f"| **OVERALL** | **{total_planted}** | **{total_caught}** | **{total_missed}** | "
            f"**{total_fp}** | **{overall_precision:.2f}** | **{overall_recall:.2f}** | **{avg_latency}s** |"
        )

    if session is not None:
        await session.close()
    if engine is not None:
        await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
