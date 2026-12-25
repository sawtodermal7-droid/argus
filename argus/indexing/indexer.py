"""Repository indexing pipeline: tarball ingestion, chunking, batched embeddings, and commit retention."""

import logging
from sqlalchemy import delete, func, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from argus.db.models import CodeChunk, IndexedCommit
from argus.github.client import GitHubClient
from argus.indexing.chunker import Chunk, chunk_file
from argus.indexing.embeddings import Embedder
from argus.indexing.repo_files import extract_repo_files

logger = logging.getLogger(__name__)


async def index_repo_commit(
    repo: str,
    commit_sha: str,
    session: AsyncSession,
    github_client: GitHubClient,
    embedder: Embedder,
    max_files: int = 500,
    batch_size: int = 64,
) -> int:
    """Index all source code in a repository commit into code_chunks.

    Idempotent and Atomic:
    - If IndexedCommit exists for (repo, commit_sha), indexing is skipped.
    - If partial chunks exist from an earlier interrupted run without an
      IndexedCommit marker, they are purged before indexing begins.
    - Chunks, the IndexedCommit completion marker, and retention pruning are
      committed in a single atomic transaction.
    - After inserting new chunks, deletes chunks for older commits of this repository,
      keeping only the 2 most recent commits.

    Returns:
        Number of chunks indexed.
    """
    # Serialize concurrent indexing of the same (repo, commit_sha) on PostgreSQL
    # so two workers cannot delete each other's in-flight chunks or collide on unique keys.
    try:
        bind = session.get_bind()
        is_postgres = getattr(getattr(bind, "dialect", None), "name", None) == "postgresql"
    except Exception:
        is_postgres = False

    if is_postgres:
        lock_key = f"argus:index:{repo}:{commit_sha}"
        await session.execute(
            text("SELECT pg_advisory_xact_lock(hashtext(:lock_key))"),
            {"lock_key": lock_key},
        )

    # 1. Idempotency check: skip if commit is already marked as completely indexed
    exists_stmt = select(IndexedCommit.id).where(
        IndexedCommit.repo_full_name == repo,
        IndexedCommit.commit_sha == commit_sha,
    ).limit(1)
    existing_id = await session.scalar(exists_stmt)
    if existing_id is not None:
        logger.info(
            "Repository %s commit %s already indexed. Skipping.",
            repo,
            commit_sha,
        )
        return 0

    # Clean up any partial/orphan chunks left by an earlier interrupted run
    await session.execute(
        delete(CodeChunk).where(
            CodeChunk.repo_full_name == repo,
            CodeChunk.commit_sha == commit_sha,
        )
    )

    # 2. Download repository archive at commit
    logger.info("Downloading tarball archive for %s@%s", repo, commit_sha)
    archive_bytes = await github_client.download_repo_archive(repo, commit_sha)

    # 3. Extract and filter source files
    files = list(extract_repo_files(archive_bytes, max_files=max_files))
    if not files:
        logger.warning("No reviewable source files extracted for %s@%s", repo, commit_sha)
        marker = IndexedCommit(
            repo_full_name=repo,
            commit_sha=commit_sha,
            chunk_count=0,
        )
        session.add(marker)
        await session.commit()
        return 0

    # 4. Generate line-window chunks for all files
    all_chunks: list[Chunk] = []
    for rel_path, content in files:
        file_chunks = chunk_file(rel_path, content)
        all_chunks.extend(file_chunks)

    if not all_chunks:
        marker = IndexedCommit(
            repo_full_name=repo,
            commit_sha=commit_sha,
            chunk_count=0,
        )
        session.add(marker)
        await session.commit()
        return 0

    logger.info(
        "Generated %s chunks across %s files for %s@%s. Computing embeddings...",
        len(all_chunks),
        len(files),
        repo,
        commit_sha,
    )

    # 5. Batched embedding generation and chunk model creation
    try:
        chunk_records: list[CodeChunk] = []
        for i in range(0, len(all_chunks), batch_size):
            batch = all_chunks[i : i + batch_size]
            contents = [c.content for c in batch]
            embeddings = await embedder.embed(contents)

            for chunk, emb in zip(batch, embeddings):
                record = CodeChunk(
                    repo_full_name=repo,
                    commit_sha=commit_sha,
                    path=chunk.path,
                    start_line=chunk.start_line,
                    end_line=chunk.end_line,
                    content=chunk.content,
                    embedding=emb,
                )
                chunk_records.append(record)

        session.add_all(chunk_records)
        marker = IndexedCommit(
            repo_full_name=repo,
            commit_sha=commit_sha,
            chunk_count=len(chunk_records),
        )
        session.add(marker)
        await session.flush()

        # 6. Retention policy: keep only the two most recent commits for this repo
        commits_stmt = (
            select(IndexedCommit.commit_sha)
            .where(IndexedCommit.repo_full_name == repo)
            .order_by(IndexedCommit.id.desc())
        )
        commits_result = await session.scalars(commits_stmt)
        all_indexed_commits = commits_result.all()

        if len(all_indexed_commits) > 2:
            commits_to_keep = set(all_indexed_commits[:2])
            commits_to_delete = [
                c for c in all_indexed_commits if c not in commits_to_keep
            ]
            if commits_to_delete:
                await session.execute(
                    delete(CodeChunk).where(
                        CodeChunk.repo_full_name == repo,
                        CodeChunk.commit_sha.in_(commits_to_delete),
                    )
                )
                await session.execute(
                    delete(IndexedCommit).where(
                        IndexedCommit.repo_full_name == repo,
                        IndexedCommit.commit_sha.in_(commits_to_delete),
                    )
                )
                logger.info(
                    "Pruned chunks for %s from older commits: %s (retained: %s)",
                    repo,
                    commits_to_delete,
                    commits_to_keep,
                )

        await session.commit()
        return len(chunk_records)
    except IntegrityError:
        await session.rollback()
        already_indexed = await session.scalar(
            select(IndexedCommit.id)
            .where(
                IndexedCommit.repo_full_name == repo,
                IndexedCommit.commit_sha == commit_sha,
            )
            .limit(1)
        )
        if already_indexed is not None:
            logger.info(
                "Repository %s commit %s was concurrently indexed by another worker. Skipping.",
                repo,
                commit_sha,
            )
            return 0
        raise
    except Exception:
        await session.rollback()
        raise
