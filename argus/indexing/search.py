"""Hybrid code retrieval combining pgvector semantic search and PostgreSQL full-text search with RRF."""

from dataclasses import dataclass
import re
from typing import Any
from sqlalchemy import func, select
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


async def hybrid_search(
    repo: str,
    commit_sha: str,
    query: str,
    session: AsyncSession,
    embedder: Embedder,
    limit: int = 10,
    k: int = 60,
) -> list[SearchResult]:
    """Execute hybrid search over indexed repository code.

    Combines:
    1. Vector semantic search (pgvector cosine distance).
    2. Full-text keyword search (plainto_tsquery('simple', ...) with ts_rank).
    3. Merges rankings using Reciprocal Rank Fusion (RRF).

    Returns top chunks with path and line range.
    """
    candidate_limit = max(limit * 2, 20)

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

        vec_ids = [c.id for c in vec_chunks]
        fts_ids = [c.id for c in fts_chunks]

        merged_scores = rrf_merge([vec_ids, fts_ids], k=k)
        all_chunks_by_id = {c.id: c for c in all_chunks}
        results: list[SearchResult] = []
        for chunk_id, score in merged_scores[:limit]:
            chunk = all_chunks_by_id.get(chunk_id)
            if chunk:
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
        return results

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

    # 3. Fuse ranked lists with RRF
    vec_ids = [c.id for c in vec_chunks]
    fts_ids = [c.id for c in fts_chunks]

    merged_scores = rrf_merge([vec_ids, fts_ids], k=k)

    # Map chunks by ID
    all_chunks_by_id = {c.id: c for c in list(vec_chunks) + list(fts_chunks)}

    # Return top N results
    results: list[SearchResult] = []
    for chunk_id, score in merged_scores[:limit]:
        chunk = all_chunks_by_id.get(chunk_id)
        if chunk:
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

    return results
