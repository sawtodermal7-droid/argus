"""Retrieval-only benchmark evaluating Vector, Full-Text, and Hybrid (RRF) search.

Usage:
    python -m eval.run_retrieval_eval --db-url postgresql+asyncpg://argus:argus@localhost:5432/argus_retrieval_eval

No LLM / Groq calls are made. Queries are built with `extract_query_from_diff`
exactly as `node_retrieve` does in `argus/review/graph.py`.
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from argus.db.models import CodeChunk, IndexedCommit
from argus.db.session import create_engine_and_sessionmaker
from argus.indexing.embeddings import FastEmbedEmbedder
from argus.indexing.search import build_fts_or_query, hybrid_search
from argus.review.graph import extract_query_from_diff

DEFAULT_DB_URL = "postgresql+asyncpg://argus:argus@localhost:5432/argus_retrieval_eval"


def _is_gold_match(chunk: dict[str, Any], gold_chunks: list[dict[str, Any]]) -> bool:
    for g in gold_chunks:
        if (
            chunk["path"] == g["path"]
            and chunk["start_line"] == g["start_line"]
            and chunk["end_line"] == g["end_line"]
        ):
            return True
    return False


def _score_rankings(
    retrieved: list[dict[str, Any]], gold_chunks: list[dict[str, Any]]
) -> dict[str, Any]:
    first_rank: int | None = None
    for idx, item in enumerate(retrieved, start=1):
        if _is_gold_match(item, gold_chunks):
            first_rank = idx
            break
    hit_at_3 = first_rank is not None and first_rank <= 3
    hit_at_10 = first_rank is not None and first_rank <= 10
    rr = (1.0 / first_rank) if first_rank is not None else 0.0
    return {
        "first_gold_rank": first_rank,
        "hit_at_3": hit_at_3,
        "hit_at_10": hit_at_10,
        "reciprocal_rank": rr,
    }


async def _vector_only(
    repo: str,
    commit_sha: str,
    query: str,
    session: AsyncSession,
    embedder: FastEmbedEmbedder,
    limit: int = 10,
) -> list[dict[str, Any]]:
    query_vec = (await embedder.embed([query]))[0]
    dist_expr = CodeChunk.embedding.cosine_distance(query_vec)
    stmt = (
        select(CodeChunk, dist_expr.label("distance"))
        .where(
            CodeChunk.repo_full_name == repo,
            CodeChunk.commit_sha == commit_sha,
        )
        .order_by(dist_expr)
        .limit(limit)
    )
    rows = (await session.execute(stmt)).all()
    return [
        {
            "chunk_id": chunk.id,
            "path": chunk.path,
            "start_line": chunk.start_line,
            "end_line": chunk.end_line,
            "score": round(float(1.0 - distance), 6),
        }
        for chunk, distance in rows
    ]


async def _fts_only(
    repo: str,
    commit_sha: str,
    query: str,
    session: AsyncSession,
    limit: int = 10,
) -> list[dict[str, Any]]:
    or_query = build_fts_or_query(query)
    if not or_query:
        return []
    ts_query = func.to_tsquery("simple", or_query)
    rank_expr = func.ts_rank(CodeChunk.tsv, ts_query)
    stmt = (
        select(CodeChunk, rank_expr.label("rank"))
        .where(
            CodeChunk.repo_full_name == repo,
            CodeChunk.commit_sha == commit_sha,
            CodeChunk.tsv.op("@@")(ts_query),
        )
        .order_by(rank_expr.desc())
        .limit(limit)
    )
    rows = (await session.execute(stmt)).all()
    return [
        {
            "chunk_id": chunk.id,
            "path": chunk.path,
            "start_line": chunk.start_line,
            "end_line": chunk.end_line,
            "score": round(float(rank), 6),
        }
        for chunk, rank in rows
    ]


async def _hybrid_rrf(
    repo: str,
    commit_sha: str,
    query: str,
    session: AsyncSession,
    embedder: FastEmbedEmbedder,
    limit: int = 10,
) -> list[dict[str, Any]]:
    results = await hybrid_search(
        repo=repo,
        commit_sha=commit_sha,
        query=query,
        session=session,
        embedder=embedder,
        limit=limit,
    )
    return [
        {
            "chunk_id": r.chunk_id,
            "path": r.path,
            "start_line": r.start_line,
            "end_line": r.end_line,
            "score": round(float(r.score), 6),
        }
        for r in results
    ]


async def run_eval(db_url: str, tasks_path: Path, output_path: Path) -> None:
    spec = json.loads(tasks_path.read_text(encoding="utf-8"))
    repo_info = spec["repo"]
    repo = repo_info["name"]
    commit_sha = repo_info["commit"]
    tasks = spec["tasks"]

    engine, sessionmaker = create_engine_and_sessionmaker(db_url)
    embedder = FastEmbedEmbedder()

    async with sessionmaker() as session:
        indexed = await session.scalar(
            select(IndexedCommit).where(
                IndexedCommit.repo_full_name == repo,
                IndexedCommit.commit_sha == commit_sha,
            )
        )
        if indexed is None:
            raise RuntimeError(
                f"{repo}@{commit_sha} is not indexed in {db_url}"
            )

        per_task: list[dict[str, Any]] = []
        for task in tasks:
            query = extract_query_from_diff(task["file"], task["patch"])
            gold = task["gold_chunks"]

            vec_res = await _vector_only(repo, commit_sha, query, session, embedder, limit=10)
            fts_res = await _fts_only(repo, commit_sha, query, session, limit=10)
            hyb_res = await _hybrid_rrf(repo, commit_sha, query, session, embedder, limit=10)

            vec_metrics = _score_rankings(vec_res, gold)
            fts_metrics = _score_rankings(fts_res, gold)
            hyb_metrics = _score_rankings(hyb_res, gold)

            per_task.append(
                {
                    "id": task["id"],
                    "file": task["file"],
                    "query": query,
                    "fts_or_query": build_fts_or_query(query),
                    "gold_chunks": gold,
                    "vector": {**vec_metrics, "results": vec_res},
                    "fts": {**fts_metrics, "results": fts_res},
                    "hybrid_rrf": {**hyb_metrics, "results": hyb_res},
                }
            )

    await engine.dispose()

    n = len(per_task)
    summary: dict[str, Any] = {}
    for method in ("vector", "fts", "hybrid_rrf"):
        r3 = sum(1 for t in per_task if t[method]["hit_at_3"]) / n
        r10 = sum(1 for t in per_task if t[method]["hit_at_10"]) / n
        mrr = sum(t[method]["reciprocal_rank"] for t in per_task) / n
        missed_3 = [t["id"] for t in per_task if not t[method]["hit_at_3"]]
        missed_10 = [t["id"] for t in per_task if not t[method]["hit_at_10"]]
        summary[method] = {
            "recall_at_3": round(r3, 4),
            "recall_at_10": round(r10, 4),
            "mrr": round(mrr, 4),
            "hits_at_3": sum(1 for t in per_task if t[method]["hit_at_3"]),
            "hits_at_10": sum(1 for t in per_task if t[method]["hit_at_10"]),
            "total_tasks": n,
            "missed_at_3": missed_3,
            "missed_at_10": missed_10,
        }

    output = {
        "repo": repo_info,
        "summary": summary,
        "tasks": per_task,
    }
    output_path.write_text(json.dumps(output, indent=2), encoding="utf-8")

    print("\n=== Retrieval Evaluation Summary ===")
    print(f"{'Method':12s} | {'Recall@3':>10s} | {'Recall@10':>10s} | {'MRR':>8s}")
    print("-" * 50)
    for method, label in (
        ("vector", "Vector only"),
        ("fts", "FTS only"),
        ("hybrid_rrf", "Hybrid RRF"),
    ):
        s = summary[method]
        print(
            f"{label:12s} | {s['recall_at_3']:>6.1%} ({s['hits_at_3']}/{n}) | "
            f"{s['recall_at_10']:>6.1%} ({s['hits_at_10']}/{n}) | {s['mrr']:>8.4f}"
        )
    print("\nMissed at @3 / @10:")
    for method, label in (
        ("vector", "Vector only"),
        ("fts", "FTS only"),
        ("hybrid_rrf", "Hybrid RRF"),
    ):
        s = summary[method]
        print(f"  {label} missed@3  ({len(s['missed_at_3'])}): {s['missed_at_3']}")
        print(f"  {label} missed@10 ({len(s['missed_at_10'])}): {s['missed_at_10']}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db-url", default=DEFAULT_DB_URL)
    parser.add_argument("--tasks", default="eval/retrieval_tasks.json")
    parser.add_argument("--output", default="eval/retrieval_results.json")
    args = parser.parse_args()
    asyncio.run(run_eval(args.db_url, Path(args.tasks), Path(args.output)))


if __name__ == "__main__":
    main()
