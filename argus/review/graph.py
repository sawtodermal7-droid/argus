"""LangGraph 3-node code review workflow: retrieve -> review -> summarize."""

import json
import logging
import os
import re
from typing import Any, Literal, Optional, TypedDict
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from argus.config import get_settings
from argus.indexing.embeddings import Embedder, FastEmbedEmbedder
from argus.indexing.search import hybrid_search
from argus.review.cache import FakeReviewCache, ReviewCache
from argus.review.llm import FakeGroqClient, GroqClient, LLMClient
from argus.review.prompts import (
    PROMPT_VERSION,
    SYSTEM_PROMPT,
    build_review_prompt,
)
from argus.review.rate_limit import FakeRateLimiter, RateLimiter

logger = logging.getLogger(__name__)

COMMON_KEYWORDS = {
    "def",
    "class",
    "import",
    "from",
    "return",
    "self",
    "none",
    "true",
    "false",
    "const",
    "let",
    "var",
    "function",
    "public",
    "private",
    "protected",
    "static",
    "void",
    "if",
    "else",
    "for",
    "while",
    "try",
    "except",
    "catch",
    "finally",
    "new",
    "this",
    "async",
    "await",
}


class CommentModel(BaseModel):
    """Pydantic model representing a single review comment."""

    path: str
    line: int
    severity: Literal["low", "medium", "high", "critical"]
    message: str

    model_config = ConfigDict(extra="ignore")


class ReviewOutput(BaseModel):
    """Expected JSON response from LLM review."""

    comments: list[CommentModel] = Field(default_factory=list)

    model_config = ConfigDict(extra="ignore")


class ReviewState(TypedDict):
    """Typed state flowing through the 3-node LangGraph review graph."""

    files: list[dict[str, Any]]
    repo: str
    commit_sha: str
    pr_number: int
    retrieved_contexts: dict[str, list[str]]
    comments: list[dict[str, Any]]
    summary: str
    failed_files: list[str]


def estimate_tokens(text: str) -> int:
    """Estimate token count as characters / 4."""
    return max(1, len(text) // 4)


def split_diff_patch(patch: str, max_tokens: int = 3000) -> list[str]:
    """Split a diff patch into pieces under max_diff_tokens_per_call.

    Splits along hunk boundaries (lines starting with '@@ ') where possible.
    """
    max_chars = max_tokens * 4
    if len(patch) <= max_chars:
        return [patch]

    # Split into hunks preserving delimiter
    raw_hunks = re.split(r"(?=(?:^@@ ))", patch, flags=re.MULTILINE)
    hunks = [h for h in raw_hunks if h.strip()]

    pieces: list[str] = []
    current_piece: list[str] = []
    current_len = 0

    for hunk in hunks:
        hunk_len = len(hunk)
        # If single hunk exceeds max_chars, slice it by lines
        if hunk_len > max_chars:
            if current_piece:
                pieces.append("".join(current_piece))
                current_piece = []
                current_len = 0

            lines = hunk.splitlines(keepends=True)
            chunk_lines: list[str] = []
            chunk_len = 0
            for line in lines:
                if chunk_len + len(line) > max_chars and chunk_lines:
                    pieces.append("".join(chunk_lines))
                    chunk_lines = []
                    chunk_len = 0
                chunk_lines.append(line)
                chunk_len += len(line)
            if chunk_lines:
                pieces.append("".join(chunk_lines))
            continue

        if current_len + hunk_len > max_chars:
            pieces.append("".join(current_piece))
            current_piece = [hunk]
            current_len = hunk_len
        else:
            current_piece.append(hunk)
            current_len += hunk_len

    if current_piece:
        pieces.append("".join(current_piece))

    return pieces or [patch]


_QUERY_STOPWORDS = COMMON_KEYWORDS | {
    "str",
    "int",
    "bool",
    "float",
    "bytes",
    "list",
    "dict",
    "set",
    "tuple",
    "any",
    "optional",
    "union",
    "sequence",
    "type",
    "object",
    "the",
    "and",
    "with",
    "not",
    "len",
    "app",
    "src",
    "added",
    "module",
    "file",
    "files",
    "http",
    "handler",
    "handlers",
    "provides",
    "wrapper",
    "version",
}


def _extract_filtered_tokens(lines: list[str]) -> list[str]:
    """Extract unique, non-stopword identifiers from code lines in order."""
    tokens = re.findall(r"\b[A-Za-z_][A-Za-z0-9_]{2,}\b", "\n".join(lines))
    seen: set[str] = set()
    out: list[str] = []
    for tok in tokens:
        lower = tok.lower()
        if lower in _QUERY_STOPWORDS or lower in seen:
            continue
        seen.add(lower)
        out.append(lower)
    return out


def extract_query_from_diff(path: str, patch: str) -> str:
    """Extract significant identifiers from diff code lines for hybrid search."""
    added_lines: list[str] = []
    removed_lines: list[str] = []
    context_lines: list[str] = []
    for line in patch.splitlines():
        if line.startswith(("diff --git ", "index ", "--- ", "+++ ", "@@ ")):
            continue
        if line.startswith("+"):
            added_lines.append(line[1:])
        elif line.startswith("-"):
            removed_lines.append(line[1:])
        else:
            context_lines.append(line)

    added_tokens = _extract_filtered_tokens(added_lines)
    removed_tokens = _extract_filtered_tokens(removed_lines)
    context_tokens = _extract_filtered_tokens(context_lines)

    # Reserve room for both added and removed identifiers, then fill up to 10.
    selected: list[str] = []
    seen: set[str] = set()

    def _add_up_to(candidates: list[str], limit: int) -> None:
        for tok in candidates:
            if len(selected) >= limit:
                break
            if tok not in seen:
                seen.add(tok)
                selected.append(tok)

    _add_up_to(added_tokens, 6)
    _add_up_to(removed_tokens, 10)
    _add_up_to(added_tokens, 10)
    _add_up_to(context_tokens, 10)

    stem = os.path.splitext(os.path.basename(path))[0].lower()
    if stem and stem not in seen and stem not in _QUERY_STOPWORDS:
        selected.append(stem)
    return " ".join(selected)


def create_review_graph(
    session: Optional[AsyncSession] = None,
    embedder: Optional[Embedder] = None,
    llm: Optional[LLMClient] = None,
    rate_limiter: Optional[RateLimiter] = None,
    cache: Optional[ReviewCache] = None,
    max_diff_tokens_per_call: int = 3000,
) -> Any:
    """Construct a LangGraph instance with retrieve, review, and summarize nodes."""
    settings = get_settings()
    active_embedder = embedder or FastEmbedEmbedder()
    active_llm = llm or (
        GroqClient(api_key=settings.groq_api_key, model=settings.groq_model)
        if settings.groq_api_key
        else FakeGroqClient()
    )
    active_limiter = rate_limiter or FakeRateLimiter()
    active_cache = cache or FakeReviewCache()

    async def node_retrieve(state: ReviewState) -> dict[str, Any]:
        """Node 1: For each reviewable file, fetch related context via hybrid search."""
        contexts: dict[str, list[str]] = {}

        if session is not None:
            for file_info in state.get("files", []):
                path = file_info.get("filename", "")
                patch = file_info.get("patch", "")
                if not patch:
                    continue

                query = extract_query_from_diff(path, patch)
                try:
                    search_results = await hybrid_search(
                        repo=state["repo"],
                        commit_sha=state["commit_sha"],
                        query=query,
                        session=session,
                        embedder=active_embedder,
                        limit=3,
                        changed_path=path,
                        changed_patch=patch,
                        enable_definition_lookup=settings.enable_definition_lookup,
                        enable_test_doc_demotion=settings.enable_test_doc_demotion,
                        enable_diff_line_exclusion=settings.enable_diff_line_exclusion,
                    )
                    contexts[path] = [r.content for r in search_results]
                except Exception as exc:
                    logger.warning("Hybrid search failed for %s: %s", path, exc)
                    contexts[path] = []

        return {"retrieved_contexts": contexts}

    async def node_review(state: ReviewState) -> dict[str, Any]:
        """Node 2: Review each file diff with rate limiting, per-file caching, and JSON validation retry."""
        all_comments: list[dict[str, Any]] = []
        failed_files: list[str] = []
        retrieved_contexts = state.get("retrieved_contexts", {})

        for file_info in state.get("files", []):
            path = file_info.get("filename", "")
            patch = file_info.get("patch", "")
            if not patch:
                continue

            # Check per-file cache first
            cached = await active_cache.get(
                repo=state["repo"],
                pr_number=state["pr_number"],
                head_sha=state["commit_sha"],
                path=path,
                patch=patch,
                prompt_version=PROMPT_VERSION,
            )
            if cached is not None:
                all_comments.extend(cached)
                continue

            file_contexts = retrieved_contexts.get(path, [])
            patch_pieces = split_diff_patch(
                patch, max_tokens=max_diff_tokens_per_call
            )
            file_comments: list[dict[str, Any]] = []
            file_has_error = False

            for piece in patch_pieces:
                user_prompt = build_review_prompt(path, piece, file_contexts)
                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ]
                est_tokens = estimate_tokens(SYSTEM_PROMPT + user_prompt)

                # Acquire rate limiter slot
                await active_limiter.acquire(est_tokens)

                # Attempt 1: Call LLM (let timeouts, 429, 5xx, and Redis errors propagate for worker retry)
                raw_content = await active_llm.chat_completion(
                    messages=messages,
                    temperature=0.1,
                    json_mode=True,
                )
                try:
                    validated = ReviewOutput.model_validate_json(raw_content)
                except (ValidationError, ValueError, TypeError) as first_exc:
                    logger.warning(
                        "LLM output parsing failed for %s: %s. Retrying once...",
                        path,
                        first_exc,
                    )
                    # Retry once on invalid JSON / schema mismatch
                    retry_messages = list(messages) + [
                        {
                            "role": "user",
                            "content": "Your previous response was not valid JSON matching the schema. Please return strictly valid JSON now.",
                        }
                    ]
                    await active_limiter.acquire(est_tokens)
                    retry_content = await active_llm.chat_completion(
                        messages=retry_messages,
                        temperature=0.1,
                        json_mode=True,
                    )
                    try:
                        validated = ReviewOutput.model_validate_json(
                            retry_content
                        )
                    except (ValidationError, ValueError, TypeError) as retry_exc:
                        logger.error(
                            "Review permanently failed for %s after retry: %s",
                            path,
                            retry_exc,
                        )
                        file_has_error = True
                        break

                for c in validated.comments:
                    file_comments.append(c.model_dump())

            if file_has_error:
                failed_files.append(path)
            else:
                # Save into per-file cache (24h TTL)
                await active_cache.set(
                    repo=state["repo"],
                    pr_number=state["pr_number"],
                    head_sha=state["commit_sha"],
                    path=path,
                    patch=patch,
                    prompt_version=PROMPT_VERSION,
                    comments=file_comments,
                    ttl_seconds=86400,
                )
                all_comments.extend(file_comments)

        return {"comments": all_comments, "failed_files": failed_files}

    async def node_summarize(state: ReviewState) -> dict[str, Any]:
        """Node 3: Generate a concise summary of review findings."""
        comments = state.get("comments", [])
        files = state.get("files", [])
        failed_files = state.get("failed_files", [])

        if comments:
            crit = sum(1 for c in comments if c.get("severity") == "critical")
            high = sum(1 for c in comments if c.get("severity") == "high")
            med = sum(1 for c in comments if c.get("severity") == "medium")
            low = sum(1 for c in comments if c.get("severity") == "low")
            summary = (
                f"Argus analyzed {len(files)} file(s) and detected {len(comments)} issue(s) "
                f"({crit} critical, {high} high, {med} medium, {low} low)."
            )
        elif failed_files:
            summary = (
                f"Argus could not complete review for {len(failed_files)} of "
                f"{len(files)} file(s)."
            )
        else:
            summary = f"Argus analyzed {len(files)} file(s). No bugs or security issues detected."

        if failed_files:
            summary += f" (Review incomplete for: {', '.join(failed_files)})"

        return {"summary": summary}

    # Assemble LangGraph workflow
    workflow = StateGraph(ReviewState)
    workflow.add_node("retrieve", node_retrieve)
    workflow.add_node("review", node_review)
    workflow.add_node("summarize", node_summarize)

    workflow.add_edge(START, "retrieve")
    workflow.add_edge("retrieve", "review")
    workflow.add_edge("review", "summarize")
    workflow.add_edge("summarize", END)

    return workflow.compile()


async def review_diff(
    files: list[dict[str, Any]],
    repo: str,
    commit_sha: str,
    pr_number: int = 0,
    session: Optional[AsyncSession] = None,
    embedder: Optional[Embedder] = None,
    llm: Optional[LLMClient] = None,
    rate_limiter: Optional[RateLimiter] = None,
    cache: Optional[ReviewCache] = None,
    max_diff_tokens_per_call: int = 3000,
) -> dict[str, Any]:
    """Pure entry point for reviewing PR diff files via LangGraph.

    Does NOT depend on GitHub API credentials, enabling direct invocation by
    Stage 6 offline evaluation runners.
    """
    graph = create_review_graph(
        session=session,
        embedder=embedder,
        llm=llm,
        rate_limiter=rate_limiter,
        cache=cache,
        max_diff_tokens_per_call=max_diff_tokens_per_call,
    )

    initial_state: ReviewState = {
        "files": files,
        "repo": repo,
        "commit_sha": commit_sha,
        "pr_number": pr_number,
        "retrieved_contexts": {},
        "comments": [],
        "summary": "",
        "failed_files": [],
    }

    final_state = await graph.ainvoke(initial_state)
    return {
        "comments": final_state.get("comments", []),
        "summary": final_state.get("summary", ""),
        "failed_files": final_state.get("failed_files", []),
    }
