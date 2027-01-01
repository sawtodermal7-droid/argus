"""Hybrid code retrieval combining pgvector semantic search and PostgreSQL full-text search with RRF."""

from dataclasses import dataclass
import os
import re
from typing import Any, Optional
from sqlalchemy import func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from argus.db.models import CodeChunk
from argus.indexing.embeddings import Embedder


@dataclass(frozen=True)
class SearchResult:
    """A scored code chunk returned by hybrid search."""

    chunk_id: int
    path: str
    start_line: int
    end_line: int
    content: str
    score: float


def rrf_merge(
    ranked_lists: list[list[Any]],
    k: int = 60,
) -> list[tuple[Any, float]]:
    """Reciprocal Rank Fusion (RRF) to merge multiple ranked result lists.

    Formula:
        Score(d) = sum(1 / (k + rank_m(d))) for each list m containing item d.
        rank_m(d) is 1-based (1, 2, 3, ...).

    Args:
        ranked_lists: List of ordered lists (each ordered from most to least relevant).
        k: Smoothing constant (default 60, as established in information retrieval literature).

    Returns:
        List of (item, combined_score) tuples sorted descending by score.
    """
    scores: dict[Any, float] = {}

    for ranked_list in ranked_lists:
        for rank, item in enumerate(ranked_list, start=1):
            scores[item] = scores.get(item, 0.0) + (1.0 / (k + rank))

    # Sort descending by fused RRF score
    return sorted(scores.items(), key=lambda item_score: item_score[1], reverse=True)


_FTS_NOISE = {"py", "js", "ts", "tsx", "jsx", "go", "rs", "rb", "md"}


def build_fts_or_query(query: str, max_terms: int = 16) -> str:
    """Build a syntax-safe PostgreSQL OR tsquery string from arbitrary code/text.

    Extracts only alphanumeric/underscore identifiers so code punctuation
    (dots, parens, operators, quotes) can never trigger to_tsquery syntax errors.
    """
    raw_tokens = re.findall(r"[A-Za-z0-9_]+", query)
    seen: set[str] = set()
    terms: list[str] = []
    for tok in raw_tokens:
        lower = tok.lower()
        if len(lower) < 2 or lower in _FTS_NOISE or lower in seen:
            continue
        seen.add(lower)
        terms.append(lower)
        if len(terms) >= max_terms:
            break
    return " | ".join(terms)


_CALL_NAME_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]{1,})\s*\(")
_IGNORE_CALL_NAMES = {
    "if",
    "for",
    "while",
    "return",
    "yield",
    "print",
    "len",
    "str",
    "int",
    "float",
    "bool",
    "list",
    "dict",
    "set",
    "tuple",
    "range",
    "enumerate",
    "zip",
    "isinstance",
    "issubclass",
    "getattr",
    "setattr",
    "hasattr",
    "super",
    "type",
    "any",
    "all",
    "min",
    "max",
    "sum",
    "sorted",
    "open",
    "Exception",
    "ValueError",
    "TypeError",
    "KeyError",
    "RuntimeError",
    "AssertionError",
}
_HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")


def is_test_or_doc_path(path: str) -> bool:
    """Return True if path belongs to tests, docs, or changelogs."""
    norm = path.replace("\\", "/").lower()
    parts = norm.split("/")
    if any(
        seg in {"test", "tests", "testing", "doc", "docs", "changelog"}
        for seg in parts[:-1]
    ):
        return True
    base = parts[-1]
    if base.startswith("test_") or base.endswith(("_test.py", ".md", ".rst")):
        return True
    return False


def extract_changed_line_numbers(patch: str) -> set[int]:
    """Return 1-based new-file line numbers touched by hunks in a unified diff."""
    changed: set[int] = set()
    new_line = 0
    in_hunk = False
    for line in patch.splitlines():
        m = _HUNK_RE.match(line)
        if m:
            new_line = int(m.group(1))
            count = int(m.group(2)) if m.group(2) is not None else 1
            if count == 0:
                changed.add(new_line)
            in_hunk = True
            continue
        if not in_hunk:
            continue
        if line.startswith("+"):
            changed.add(new_line)
            new_line += 1
        elif line.startswith(" "):
            new_line += 1
        elif line.startswith("-"):
            changed.add(new_line)
    return changed


def extract_called_names_from_diff(patch: str) -> list[str]:
    """Extract function/class names called in added or removed diff lines."""
    names: list[str] = []
    seen: set[str] = set()
    for line in patch.splitlines():
        if line.startswith(("diff --git ", "index ", "--- ", "+++ ", "@@ ")):
            continue
        if not line.startswith(("+", "-")):
            continue
        code_line = line[1:]
        for match in _CALL_NAME_RE.finditer(code_line):
            name = match.group(1)
            if name in _IGNORE_CALL_NAMES or name in seen:
                continue
            seen.add(name)
            names.append(name)
    return names


def _parse_import_hints(content: str, changed_path: str) -> dict[str, list[str]]:
    """Map imported symbol names to candidate module path fragments."""
    hints: dict[str, list[str]] = {}
    pkg_parts = changed_path.replace("\\", "/").split("/")[:-1]

    for raw_line in content.splitlines():
        line = raw_line.strip()
        m_from = re.match(r"^from\s+(\.{0,3}[A-Za-z0-9_\.]*)\s+import\s+(.+)$", line)
        if m_from:
            mod_raw, names_raw = m_from.group(1), m_from.group(2)
            dots = len(mod_raw) - len(mod_raw.lstrip("."))
            mod_rest = mod_raw.lstrip(".")
            if dots > 0:
                base_parts = pkg_parts[: max(0, len(pkg_parts) - (dots - 1))]
                mod_path = "/".join(base_parts + ([mod_rest.replace(".", "/")] if mod_rest else []))
            else:
                mod_path = mod_rest.replace(".", "/")
            for part in names_raw.split(","):
                sym = part.strip().split(" as ")[0].strip()
                if sym and sym != "*":
                    hints.setdefault(sym, []).append(mod_path)
            continue

        m_imp = re.match(r"^import\s+([A-Za-z0-9_\.]+)(?:\s+as\s+([A-Za-z0-9_]+))?", line)
        if m_imp:
            mod = m_imp.group(1)
            alias = m_imp.group(2) or mod.split(".")[-1]
            hints.setdefault(alias, []).append(mod.replace(".", "/"))
    return hints


def _chunk_defines_symbol(content: str, symbol: str) -> bool:
    pat = re.compile(rf"^\s*(?:async\s+def|def|class)\s+{re.escape(symbol)}\b", re.M)
    return bool(pat.search(content))


def _import_match_score(
    chunk_path: str, symbol: str, import_hints: dict[str, list[str]], changed_path: str
) -> int:
    norm = chunk_path.replace("\\", "/")
    score = 0
    for hint in import_hints.get(symbol, []):
        if hint and hint in norm:
            score += 10
    if not is_test_or_doc_path(norm):
        score += 3
    if changed_path:
        changed_dir = "/".join(changed_path.replace("\\", "/").split("/")[:-1])
        if changed_dir and norm.startswith(changed_dir + "/"):
            score += 1
    return score


async def _lookup_definition_chunks(
    repo: str,
    commit_sha: str,
    changed_path: str,
    changed_patch: str,
    session: AsyncSession,
    max_slots: int = 2,
) -> list[CodeChunk]:
    """Fetch defining chunks (plus next chunk) for names called in +/- diff lines."""
    if max_slots <= 0:
        return []
    called_names = extract_called_names_from_diff(changed_patch)
    if not called_names:
        return []

    # Gather import hints from the changed file's indexed chunks and the diff itself.
    import_text_parts = [changed_patch]
    if changed_path:
        file_chunks = (
            await session.scalars(
                select(CodeChunk)
                .where(
                    CodeChunk.repo_full_name == repo,
                    CodeChunk.commit_sha == commit_sha,
                    CodeChunk.path == changed_path,
                )
                .order_by(CodeChunk.start_line)
            )
        ).all()
        import_text_parts.extend(c.content for c in file_chunks[:4])
    import_hints = _parse_import_hints("\n".join(import_text_parts), changed_path)

    # Query candidate chunks containing def/class <name>
    like_clauses = []
    for name in called_names[:10]:
        like_clauses.append(CodeChunk.content.contains(f"def {name}"))
        like_clauses.append(CodeChunk.content.contains(f"class {name}"))

    candidates = (
        await session.scalars(
            select(CodeChunk).where(
                CodeChunk.repo_full_name == repo,
                CodeChunk.commit_sha == commit_sha,
                or_(*like_clauses),
            )
        )
    ).all()

    selected: list[CodeChunk] = []
    selected_ids: set[int] = set()

    for name in called_names:
        if len(selected) >= max_slots:
            break
        matches = [
            c
            for c in candidates
            if c.path != changed_path and _chunk_defines_symbol(c.content, name)
        ]
        if not matches:
            continue
        matches.sort(
            key=lambda c: (
                -_import_match_score(c.path, name, import_hints, changed_path),
                c.path,
                c.start_line,
            )
        )
        best = matches[0]
        if best.id not in selected_ids:
            selected.append(best)
            selected_ids.add(best.id)

        # Include the next chunk in the same file if a slot remains
        if len(selected) < max_slots:
            next_chunk = await session.scalar(
                select(CodeChunk)
                .where(
                    CodeChunk.repo_full_name == repo,
                    CodeChunk.commit_sha == commit_sha,
                    CodeChunk.path == best.path,
                    CodeChunk.start_line > best.start_line,
                )
                .order_by(CodeChunk.start_line)
                .limit(1)
            )
            if next_chunk is not None and next_chunk.id not in selected_ids:
                selected.append(next_chunk)
                selected_ids.add(next_chunk.id)

    return selected[:max_slots]


async def hybrid_search(
    repo: str,
    commit_sha: str,
    query: str,
    session: AsyncSession,
    embedder: Embedder,
    limit: int = 10,
    k: int = 60,
    changed_path: Optional[str] = None,
    changed_patch: Optional[str] = None,
    enable_definition_lookup: bool = False,
    enable_test_doc_demotion: bool = False,
    enable_diff_line_exclusion: bool = False,
) -> list[SearchResult]:
    """Execute hybrid search over indexed repository code.

    Combines:
    1. Vector semantic search (pgvector cosine distance).
    2. Full-text keyword search (plainto_tsquery('simple', ...) with ts_rank).
    3. Merges rankings using Reciprocal Rank Fusion (RRF).

    Returns top chunks with path and line range.
    """
    candidate_limit = max(limit * 4, 40) if enable_test_doc_demotion else max(limit * 2, 20)
    changed_lines: set[int] = (
        extract_changed_line_numbers(changed_patch)
        if (enable_diff_line_exclusion and changed_path and changed_patch)
        else set()
    )
    demote_tests_docs = enable_test_doc_demotion and not (
        changed_path and is_test_or_doc_path(changed_path)
    )

    def _overlaps_changed_lines(chunk: CodeChunk) -> bool:
        if not changed_lines or chunk.path != changed_path:
            return False
        return any(chunk.start_line <= ln <= chunk.end_line for ln in changed_lines)

    def _rrf_rank_with_options(
        vec_list: list[CodeChunk],
        fts_list: list[CodeChunk],
        def_chunks: list[CodeChunk],
    ) -> list[SearchResult]:
        if changed_lines:
            vec_list = [c for c in vec_list if not _overlaps_changed_lines(c)]
            fts_list = [c for c in fts_list if not _overlaps_changed_lines(c)]

        vec_ids = [c.id for c in vec_list]
        fts_ids = [c.id for c in fts_list]
        merged_scores = rrf_merge([vec_ids, fts_ids], k=k)

        if demote_tests_docs:
            by_id_tmp = {c.id: c for c in vec_list + fts_list}
            merged_scores = sorted(
                (
                    (
                        cid,
                        score * 0.25
                        if is_test_or_doc_path(by_id_tmp[cid].path)
                        else score,
                    )
                    for cid, score in merged_scores
                ),
                key=lambda item: item[1],
                reverse=True,
            )

        all_chunks_by_id = {c.id: c for c in vec_list + fts_list + def_chunks}
        results: list[SearchResult] = []
        seen_ids: set[int] = set()

        for chunk in def_chunks:
            if chunk.id not in seen_ids and not _overlaps_changed_lines(chunk):
                seen_ids.add(chunk.id)
                results.append(
                    SearchResult(
                        chunk_id=chunk.id,
                        path=chunk.path,
                        start_line=chunk.start_line,
                        end_line=chunk.end_line,
                        content=chunk.content,
                        score=1.0,
                    )
                )

        for chunk_id, score in merged_scores:
            if len(results) >= limit:
                break
            if chunk_id in seen_ids:
                continue
            chunk = all_chunks_by_id.get(chunk_id)
            if chunk:
                seen_ids.add(chunk_id)
                results.append(
                    SearchResult(
                        chunk_id=chunk.id,
                        path=chunk.path,
                        start_line=chunk.start_line,
                        end_line=chunk.end_line,
                        content=chunk.content,
                        score=score,
                    )
                )

        return results[:limit]

    def_chunks: list[CodeChunk] = []
    if enable_definition_lookup and changed_patch:
        def_slots = min(2, max(0, limit - 1))
        def_chunks = await _lookup_definition_chunks(
            repo=repo,
            commit_sha=commit_sha,
            changed_path=changed_path or "",
            changed_patch=changed_patch,
            session=session,
            max_slots=def_slots,
        )

    # Dialect check: if SQLite, perform hybrid search with in-memory scoring
    try:
        bind = session.get_bind()
        dialect_name = getattr(getattr(bind, "dialect", None), "name", None)
        is_sqlite = (dialect_name == "sqlite")
    except Exception:
        is_sqlite = False

    if is_sqlite:
        query_embeddings = await embedder.embed([query])
        query_vector = query_embeddings[0] if query_embeddings else [0.0] * 384

        stmt = select(CodeChunk).where(
            CodeChunk.repo_full_name == repo,
            CodeChunk.commit_sha == commit_sha,
        )
        all_chunks = list((await session.scalars(stmt)).all())
        if not all_chunks:
            return []

        # Vector ranking via cosine similarity
        def cosine_sim(v1: list[float], v2: list[float]) -> float:
            if not v1 or not v2:
                return 0.0
            dot = sum(a * b for a, b in zip(v1, v2))
            norm1 = sum(a * a for a in v1) ** 0.5
            norm2 = sum(b * b for b in v2) ** 0.5
            return dot / (norm1 * norm2) if (norm1 * norm2) > 0 else 0.0

        vec_scored = [
            (c, cosine_sim(query_vector, c.embedding or []))
            for c in all_chunks
        ]
        vec_scored.sort(key=lambda x: x[1], reverse=True)
        vec_chunks = [c for c, _ in vec_scored[:candidate_limit]]

        # Text ranking via token overlap
        query_tokens = set(re.findall(r"\w+", query.lower()))
        def text_score(content: str) -> float:
            if not query_tokens:
                return 0.0
            words = re.findall(r"\w+", content.lower())
            return float(sum(1 for w in words if w in query_tokens))

        fts_scored = [
            (c, text_score(c.content))
            for c in all_chunks
        ]
        fts_scored.sort(key=lambda x: x[1], reverse=True)
        fts_chunks = [c for c, _ in fts_scored[:candidate_limit]]

        return _rrf_rank_with_options(vec_chunks, fts_chunks, def_chunks)

    # 1. Vector Search Query (PostgreSQL + pgvector)
    query_embeddings = await embedder.embed([query])
    query_vector = query_embeddings[0] if query_embeddings else [0.0] * 384

    vec_stmt = (
        select(CodeChunk)
        .where(
            CodeChunk.repo_full_name == repo,
            CodeChunk.commit_sha == commit_sha,
        )
        .order_by(CodeChunk.embedding.cosine_distance(query_vector))
        .limit(candidate_limit)
    )
    vec_chunks = (await session.scalars(vec_stmt)).all()

    # 2. Postgres Full-Text Search Query (match ANY sanitized identifier, ranked by ts_rank)
    or_query = build_fts_or_query(query)
    if or_query:
        ts_query = func.to_tsquery("simple", or_query)
        fts_stmt = (
            select(CodeChunk)
            .where(
                CodeChunk.repo_full_name == repo,
                CodeChunk.commit_sha == commit_sha,
                CodeChunk.tsv.op("@@")(ts_query),
            )
            .order_by(func.ts_rank(CodeChunk.tsv, ts_query).desc())
            .limit(candidate_limit)
        )
        fts_chunks = (await session.scalars(fts_stmt)).all()
    else:
        fts_chunks = []

    # 3. Fuse ranked lists with RRF (plus optional definition lookup, demotion, and line exclusion)
    return _rrf_rank_with_options(list(vec_chunks), list(fts_chunks), def_chunks)
