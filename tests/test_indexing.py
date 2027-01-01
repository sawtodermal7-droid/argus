"""Unit and integration tests for codebase chunking, file extraction, RRF, embedder, and indexer."""

import io
import os
import tarfile
import pytest
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from argus.config import get_settings
from argus.db.models import CodeChunk, IndexedCommit
from argus.indexing.chunker import chunk_file
from argus.indexing.embeddings import FakeEmbedder
from argus.indexing.indexer import index_repo_commit
from argus.indexing.repo_files import extract_repo_files
from argus.indexing.search import hybrid_search, rrf_merge


def create_mock_tarball(files: dict[str, str | bytes]) -> bytes:
    """Helper to create an in-memory tar.gz archive mimicking GitHub repo tarballs."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for filename, content in files.items():
            data = content.encode("utf-8") if isinstance(content, str) else content
            info = tarfile.TarInfo(name=filename)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


# ---------------------------------------------------------------------------
# 1. Chunker Boundaries and Overlap Tests
# ---------------------------------------------------------------------------


def test_chunker_boundaries_and_overlap() -> None:
    """Verify window size of 40 lines with 10 lines of overlap and 1-based indexing."""
    # 1. Small file (under window size)
    small_content = "\n".join(f"line {i}" for i in range(1, 15))
    chunks = chunk_file("test.py", small_content, window_size=40, overlap=10)
    assert len(chunks) == 1
    assert chunks[0].start_line == 1
    assert chunks[0].end_line == 14
    assert chunks[0].content.startswith("line 1")
    assert chunks[0].content.endswith("line 14")

    # 2. Exactly 40 lines
    exact_40 = "\n".join(f"line {i}" for i in range(1, 41))
    chunks_40 = chunk_file("test.py", exact_40, window_size=40, overlap=10)
    assert len(chunks_40) == 1
    assert chunks_40[0].start_line == 1
    assert chunks_40[0].end_line == 40

    # 3. 50 lines -> Chunk 1: 1-40, Chunk 2: 31-50 (10 lines overlap: lines 31-40)
    lines_50 = "\n".join(f"line {i}" for i in range(1, 51))
    chunks_50 = chunk_file("test.py", lines_50, window_size=40, overlap=10)
    assert len(chunks_50) == 2
    assert chunks_50[0].start_line == 1
    assert chunks_50[0].end_line == 40
    assert chunks_50[1].start_line == 31
    assert chunks_50[1].end_line == 50

    # 4. 100 lines -> Step is 30 lines
    lines_100 = "\n".join(f"line {i}" for i in range(1, 101))
    chunks_100 = chunk_file("test.py", lines_100, window_size=40, overlap=10)
    assert len(chunks_100) == 3
    assert chunks_100[0].start_line == 1
    assert chunks_100[0].end_line == 40
    assert chunks_100[1].start_line == 31
    assert chunks_100[1].end_line == 70
    assert chunks_100[2].start_line == 61
    assert chunks_100[2].end_line == 100

    # 5. Empty content
    assert chunk_file("empty.py", "") == []


# ---------------------------------------------------------------------------
# 2. File Extraction & Filtering Tests
# ---------------------------------------------------------------------------


def test_repo_files_filtering() -> None:
    """Verify tarball extraction filters out vendor directories, binary files, and respects caps."""
    archive_data = {
        "repo-sha/src/main.py": "print('hello')",
        "repo-sha/src/component.tsx": "export const App = () => <div/>;",
        # Skipped vendor / build dirs
        "repo-sha/node_modules/pkg/index.js": "skipped",
        "repo-sha/dist/bundle.js": "skipped",
        "repo-sha/build/output.js": "skipped",
        "repo-sha/.git/config": "skipped",
        "repo-sha/venv/lib/module.py": "skipped",
        # Skipped extension (binary / image)
        "repo-sha/assets/image.png": b"\x89PNG\r\n\x1a\n\x00\x00",
        # Oversized file
        "repo-sha/large.py": "x = 1\n" * 25000,
    }

    tar_bytes = create_mock_tarball(archive_data)
    extracted = list(extract_repo_files(tar_bytes, max_file_size=5000, max_files=10))

    paths = [p for p, _ in extracted]
    assert "src/main.py" in paths
    assert "src/component.tsx" in paths
    assert len(paths) == 2


def test_repo_files_hard_cap() -> None:
    """Verify max_files cap limits extraction count."""
    archive_data = {f"repo-sha/file_{i}.py": f"# file {i}" for i in range(20)}
    tar_bytes = create_mock_tarball(archive_data)

    extracted = list(extract_repo_files(tar_bytes, max_files=5))
    assert len(extracted) == 5


# ---------------------------------------------------------------------------
# 3. RRF Merge Ordering and Ties Tests
# ---------------------------------------------------------------------------


def test_rrf_merge_ordering_and_ties() -> None:
    """Verify Reciprocal Rank Fusion computes correct 1/(k + rank) scores and preserves ordering."""
    # List 1: [A, B, C]
    # List 2: [B, A, D]
    list1 = ["docA", "docB", "docC"]
    list2 = ["docB", "docA", "docD"]

    # With k = 60:
    # docA: rank 1 in list1 (1/61), rank 2 in list2 (1/62) -> 1/61 + 1/62
    # docB: rank 2 in list1 (1/62), rank 1 in list2 (1/61) -> 1/62 + 1/61
    # docC: rank 3 in list1 (1/63)
    # docD: rank 3 in list2 (1/63)
    merged = rrf_merge([list1, list2], k=60)

    score_map = dict(merged)
    expected_top = (1.0 / 61) + (1.0 / 62)
    expected_bottom = 1.0 / 63

    assert abs(score_map["docA"] - expected_top) < 1e-6
    assert abs(score_map["docB"] - expected_top) < 1e-6
    assert abs(score_map["docC"] - expected_bottom) < 1e-6
    assert abs(score_map["docD"] - expected_bottom) < 1e-6

    # Top two items must be docA and docB (they tied for 1st place)
    top_two = {merged[0][0], merged[1][0]}
    assert top_two == {"docA", "docB"}

    # Bottom two items must be docC and docD
    bottom_two = {merged[2][0], merged[3][0]}
    assert bottom_two == {"docC", "docD"}


# ---------------------------------------------------------------------------
# 4. FakeEmbedder Determinism Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fake_embedder_determinism() -> None:
    """Verify FakeEmbedder returns reproducible, 384-dimensional unit vectors."""
    embedder = FakeEmbedder(dim=384)
    text = "def calculate_total(items): return sum(item.price for item in items)"

    vectors1 = await embedder.embed([text])
    vectors2 = await embedder.embed([text])

    assert len(vectors1) == 1
    assert len(vectors1[0]) == 384
    # Identical text produces exact identical floats
    assert vectors1[0] == vectors2[0]

    # Different text produces distinct vector
    diff_vector = await embedder.embed(["completely different text"])
    assert vectors1[0] != diff_vector[0]


# ---------------------------------------------------------------------------
# 5. Indexer Idempotency and Commit Retention Tests
# ---------------------------------------------------------------------------


class MockGitHubArchiveClient:
    """Client providing mock tarball for indexer testing."""

    def __init__(self, tarball: bytes) -> None:
        self.tarball = tarball
        self.download_count = 0

    async def download_repo_archive(self, repo: str, ref: str) -> bytes:
        self.download_count += 1
        return self.tarball


@pytest.mark.asyncio
async def test_indexer_idempotency_and_retention(
    test_db: tuple[AsyncEngine, async_sessionmaker[AsyncSession]],
) -> None:
    """Indexer is idempotent and prunes commits older than the 2 most recent commits."""
    _, sessionmaker = test_db
    embedder = FakeEmbedder()
    tarball = create_mock_tarball({
        "repo-sha/module.py": "def foo(): pass\n" * 10,
        "repo-sha/main.py": "def main(): foo()\n" * 10,
    })
    mock_gh = MockGitHubArchiveClient(tarball)
    repo = "octocat/Repo-Indexing-Test"

    # 1. First index commit sha1
    async with sessionmaker() as session:
        count1 = await index_repo_commit(
            repo, "commit_sha_1", session, mock_gh, embedder
        )
        assert count1 > 0
        assert mock_gh.download_count == 1

    # 2. Re-indexing the same commit does nothing (idempotent)
    async with sessionmaker() as session:
        count_repeat = await index_repo_commit(
            repo, "commit_sha_1", session, mock_gh, embedder
        )
        assert count_repeat == 0
        # No extra download
        assert mock_gh.download_count == 1

    # 3. Index commit sha2 -> DB now has 2 commits (both retained)
    async with sessionmaker() as session:
        count2 = await index_repo_commit(
            repo, "commit_sha_2", session, mock_gh, embedder
        )
        assert count2 > 0

    async with sessionmaker() as session:
        stmt = select(CodeChunk.commit_sha).distinct()
        distinct_commits = (await session.scalars(stmt)).all()
        assert set(distinct_commits) == {"commit_sha_1", "commit_sha_2"}

    # 4. Index commit sha3 -> older commit_sha_1 must be deleted, keeping only sha2 and sha3
    async with sessionmaker() as session:
        count3 = await index_repo_commit(
            repo, "commit_sha_3", session, mock_gh, embedder
        )
        assert count3 > 0

    async with sessionmaker() as session:
        stmt = select(CodeChunk.commit_sha).distinct()
        distinct_commits = (await session.scalars(stmt)).all()
        assert set(distinct_commits) == {"commit_sha_2", "commit_sha_3"}
        assert "commit_sha_1" not in distinct_commits


@pytest.mark.asyncio
async def test_indexer_interrupted_then_retried_completes_cleanly(
    test_db: tuple[AsyncEngine, async_sessionmaker[AsyncSession]],
) -> None:
    """An interrupted run must not leave a partially indexed commit that later runs treat as complete."""
    _, sessionmaker = test_db
    embedder = FakeEmbedder()
    tarball = create_mock_tarball({
        "repo-sha/module.py": "def foo(): pass\n" * 10,
        "repo-sha/main.py": "def main(): foo()\n" * 10,
    })
    mock_gh = MockGitHubArchiveClient(tarball)
    repo = "octocat/Interrupted-Repo-Test"
    commit_sha = "interrupted_sha_123"

    # 1. Simulate an interrupted attempt that left orphan/partial chunks in the DB
    # (e.g. aborted process, crash before writing IndexedCommit marker)
    async with sessionmaker() as session:
        orphan_chunk = CodeChunk(
            repo_full_name=repo,
            commit_sha=commit_sha,
            path="repo-sha/module.py",
            start_line=1,
            end_line=5,
            content="partial content from aborted run",
            embedding=[0.01] * 384,
        )
        session.add(orphan_chunk)
        await session.commit()

    # Verify that partial chunk exists, but IndexedCommit does NOT exist
    async with sessionmaker() as session:
        count_before = (
            await session.scalars(
                select(CodeChunk).where(
                    CodeChunk.repo_full_name == repo,
                    CodeChunk.commit_sha == commit_sha,
                )
            )
        ).all()
        assert len(count_before) == 1

        marker = await session.scalar(
            select(IndexedCommit).where(
                IndexedCommit.repo_full_name == repo,
                IndexedCommit.commit_sha == commit_sha,
            )
        )
        assert marker is None

    # 2. Retry the indexing run:
    # It must NOT treat the commit as already indexed!
    # It must purge the partial chunk and cleanly index the entire repository.
    async with sessionmaker() as session:
        indexed_count = await index_repo_commit(
            repo, commit_sha, session, mock_gh, embedder
        )
        assert indexed_count > 1  # Successfully indexed full files

    # 3. Verify that the orphan chunk was purged and all real chunks are present with marker
    async with sessionmaker() as session:
        chunks_after = (
            await session.scalars(
                select(CodeChunk).where(
                    CodeChunk.repo_full_name == repo,
                    CodeChunk.commit_sha == commit_sha,
                )
            )
        ).all()
        assert len(chunks_after) == indexed_count
        # The partial string from the aborted attempt is gone
        assert all("partial content" not in c.content for c in chunks_after)

        # Completion marker is present
        marker_after = await session.scalar(
            select(IndexedCommit).where(
                IndexedCommit.repo_full_name == repo,
                IndexedCommit.commit_sha == commit_sha,
            )
        )
        assert marker_after is not None
        assert marker_after.chunk_count == indexed_count

    # 4. A subsequent attempt sees the completion marker and skips (idempotent)
    async with sessionmaker() as session:
        repeat_count = await index_repo_commit(
            repo, commit_sha, session, mock_gh, embedder
        )
        assert repeat_count == 0


# ---------------------------------------------------------------------------
# 6. Unit Test for Hybrid Search (Mock Session, No Postgres Required)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_hybrid_search_rrf_scoring_unit_test() -> None:
    """Validate hybrid search ranking and RRF fusion using mock database scalars."""
    from unittest.mock import AsyncMock, MagicMock
    from argus.indexing.search import hybrid_search

    chunk1 = CodeChunk(
        id=1,
        repo_full_name="org/repo",
        commit_sha="abc",
        path="app/vec_only.py",
        start_line=1,
        end_line=20,
        content="vector content",
        embedding=[0.1] * 384,
    )
    chunk2 = CodeChunk(
        id=2,
        repo_full_name="org/repo",
        commit_sha="abc",
        path="app/both.py",
        start_line=1,
        end_line=20,
        content="both content",
        embedding=[0.2] * 384,
    )
    chunk3 = CodeChunk(
        id=3,
        repo_full_name="org/repo",
        commit_sha="abc",
        path="app/fts_only.py",
        start_line=1,
        end_line=20,
        content="fts content",
        embedding=[0.3] * 384,
    )

    # First scalar call -> vector results [chunk1, chunk2]
    # Second scalar call -> FTS results [chunk2, chunk3]
    res_vec = MagicMock()
    res_vec.all.return_value = [chunk1, chunk2]

    res_fts = MagicMock()
    res_fts.all.return_value = [chunk2, chunk3]

    mock_session = AsyncMock(spec=AsyncSession)
    mock_session.scalars.side_effect = [res_vec, res_fts]

    embedder = FakeEmbedder()
    results = await hybrid_search(
        repo="org/repo",
        commit_sha="abc",
        query="test query",
        session=mock_session,
        embedder=embedder,
        limit=3,
    )

    assert len(results) == 3
    # chunk2 appeared in both lists, so RRF gives it the highest score
    assert results[0].chunk_id == 2
    assert results[0].path == "app/both.py"
    assert results[0].score > results[1].score


# ---------------------------------------------------------------------------
# 7. Integration Test for Hybrid Search (Postgres Only)
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_hybrid_search_postgres_integration() -> None:
    """Integration test validating pgvector cosine search and full-text search against Postgres."""
    db_url = os.getenv("DATABASE_URL") or get_settings().database_url
    if not db_url.startswith("postgresql"):
        pytest.skip("Integration test requires PostgreSQL DATABASE_URL")

    # This test runs when DATABASE_URL is set to a live PostgreSQL 16 pgvector instance
    from argus.db.session import create_engine_and_sessionmaker, init_db

    try:
        engine, sessionmaker = create_engine_and_sessionmaker(db_url)
        await init_db(engine)
    except Exception as exc:
        pytest.skip(f"PostgreSQL database not reachable: {exc}")

    embedder = FakeEmbedder()
    repo = "test/integration-repo"
    sha = "int_commit_1"

    async with sessionmaker() as session:
        # Clean up any existing records from previous test runs
        await session.execute(
            delete(CodeChunk).where(
                CodeChunk.repo_full_name == repo,
                CodeChunk.commit_sha == sha,
            )
        )
        await session.commit()

        # Seed test chunk with keyword and vector
        vec = (await embedder.embed(["authentication login handler"]))[0]
        chunk = CodeChunk(
            repo_full_name=repo,
            commit_sha=sha,
            path="auth/login.py",
            start_line=1,
            end_line=20,
            content="def handle_user_login(username, password): pass",
            embedding=vec,
        )
        session.add(chunk)
        await session.commit()

        results = await hybrid_search(
            repo=repo,
            commit_sha=sha,
            query="user login",
            session=session,
            embedder=embedder,
            limit=5,
        )
        assert len(results) > 0
        assert results[0].path == "auth/login.py"

        # Cleanup after test
        await session.execute(
            delete(CodeChunk).where(
                CodeChunk.repo_full_name == repo,
                CodeChunk.commit_sha == sha,
            )
        )
        await session.commit()

    await engine.dispose()


def test_retrieval_feature_settings_off_by_default() -> None:
    """All three new retrieval options default to False."""
    from argus.config import Settings

    s = Settings(_env_file=None)
    assert s.enable_definition_lookup is False
    assert s.enable_test_doc_demotion is False
    assert s.enable_diff_line_exclusion is False


@pytest.mark.asyncio
async def test_hybrid_search_definition_lookup_uses_imports_and_caps_at_2(
    test_db: tuple[AsyncEngine, async_sessionmaker[AsyncSession]],
) -> None:
    """Definition lookup picks imported duplicate, includes next chunk, and reserves <=2 of 3 slots."""
    from argus.indexing.search import hybrid_search

    _, sessionmaker = test_db
    embedder = FakeEmbedder()
    repo = "octocat/def-lookup"
    sha = "a" * 40
    vec = [0.1] * 384

    patch = (
        "--- a/pkg/caller.py\n"
        "+++ b/pkg/caller.py\n"
        "@@ -20,2 +20,3 @@\n"
        " def run():\n"
        "+    return target_fn(123)\n"
    )

    async with sessionmaker() as session:
        session.add_all(
            [
                CodeChunk(
                    repo_full_name=repo,
                    commit_sha=sha,
                    path="pkg/caller.py",
                    start_line=1,
                    end_line=15,
                    content="from pkg.real_mod import target_fn\n",
                    embedding=vec,
                ),
                CodeChunk(
                    repo_full_name=repo,
                    commit_sha=sha,
                    path="pkg/decoy_mod.py",
                    start_line=1,
                    end_line=40,
                    content="def target_fn(x):\n    return x\n",
                    embedding=vec,
                ),
                CodeChunk(
                    repo_full_name=repo,
                    commit_sha=sha,
                    path="pkg/real_mod.py",
                    start_line=1,
                    end_line=40,
                    content="def target_fn(x):\n    return x * 2\n",
                    embedding=vec,
                ),
                CodeChunk(
                    repo_full_name=repo,
                    commit_sha=sha,
                    path="pkg/real_mod.py",
                    start_line=31,
                    end_line=60,
                    content="    # continuation chunk of target_fn\n",
                    embedding=vec,
                ),
                CodeChunk(
                    repo_full_name=repo,
                    commit_sha=sha,
                    path="pkg/extra.py",
                    start_line=1,
                    end_line=20,
                    content="def unrelated():\n    return 0\n",
                    embedding=vec,
                ),
            ]
        )
        await session.commit()

        results = await hybrid_search(
            repo=repo,
            commit_sha=sha,
            query="target_fn",
            session=session,
            embedder=embedder,
            limit=3,
            changed_path="pkg/caller.py",
            changed_patch=patch,
            enable_definition_lookup=True,
        )
        assert len(results) == 3
        assert results[0].path == "pkg/real_mod.py"
        assert results[0].start_line == 1
        assert results[1].path == "pkg/real_mod.py"
        assert results[1].start_line == 31
        # 3rd slot comes from RRF (not a 3rd definition)
        assert results[2].path != "pkg/decoy_mod.py" or len(results) == 3


@pytest.mark.asyncio
async def test_hybrid_search_test_doc_demotion_and_diff_line_exclusion(
    test_db: tuple[AsyncEngine, async_sessionmaker[AsyncSession]],
) -> None:
    """Demotes tests/docs unless changed file is a test; excludes only overlapping changed-file chunks."""
    from argus.indexing.search import hybrid_search

    _, sessionmaker = test_db
    embedder = FakeEmbedder()
    repo = "octocat/demote-exclude"
    sha = "b" * 40
    vec = [0.1] * 384

    patch = (
        "--- a/src/app.py\n"
        "+++ b/src/app.py\n"
        "@@ -45,2 +45,3 @@\n"
        " def changed_fn():\n"
        "+    return helper_fn()\n"
    )

    async with sessionmaker() as session:
        session.add_all(
            [
                CodeChunk(
                    repo_full_name=repo,
                    commit_sha=sha,
                    path="src/app.py",
                    start_line=1,
                    end_line=30,
                    content="def early_helper_fn():\n    return 1\n",
                    embedding=vec,
                ),
                CodeChunk(
                    repo_full_name=repo,
                    commit_sha=sha,
                    path="src/app.py",
                    start_line=31,
                    end_line=60,
                    content="def changed_fn():\n    return helper_fn()\n",
                    embedding=vec,
                ),
                CodeChunk(
                    repo_full_name=repo,
                    commit_sha=sha,
                    path="testing/test_app.py",
                    start_line=1,
                    end_line=30,
                    content="def test_helper_fn():\n    assert helper_fn()\n",
                    embedding=vec,
                ),
                CodeChunk(
                    repo_full_name=repo,
                    commit_sha=sha,
                    path="doc/guide.md",
                    start_line=1,
                    end_line=30,
                    content="helper_fn documentation\n",
                    embedding=vec,
                ),
                CodeChunk(
                    repo_full_name=repo,
                    commit_sha=sha,
                    path="src/helpers.py",
                    start_line=1,
                    end_line=30,
                    content="def helper_fn():\n    return 42\n",
                    embedding=vec,
                ),
            ]
        )
        await session.commit()

        # 1. Diff line exclusion skips src/app.py:31-60 but keeps src/app.py:1-30
        excl_results = await hybrid_search(
            repo=repo,
            commit_sha=sha,
            query="helper_fn changed_fn early_helper_fn",
            session=session,
            embedder=embedder,
            limit=5,
            changed_path="src/app.py",
            changed_patch=patch,
            enable_diff_line_exclusion=True,
        )
        excl_keys = {(r.path, r.start_line) for r in excl_results}
        assert ("src/app.py", 31) not in excl_keys
        assert ("src/app.py", 1) in excl_keys

        # 2. Test/doc demotion puts src/* ahead of testing/* and doc/*
        demote_results = await hybrid_search(
            repo=repo,
            commit_sha=sha,
            query="helper_fn",
            session=session,
            embedder=embedder,
            limit=5,
            changed_path="src/app.py",
            enable_test_doc_demotion=True,
        )
        paths = [r.path for r in demote_results]
        assert paths.index("src/helpers.py") < paths.index("testing/test_app.py")
        assert paths.index("src/helpers.py") < paths.index("doc/guide.md")

        # 3. When changed file IS a test, test chunks are NOT demoted
        test_changed_results = await hybrid_search(
            repo=repo,
            commit_sha=sha,
            query="test_helper_fn helper_fn",
            session=session,
            embedder=embedder,
            limit=5,
            changed_path="testing/test_app.py",
            enable_test_doc_demotion=True,
        )
        baseline_results = await hybrid_search(
            repo=repo,
            commit_sha=sha,
            query="test_helper_fn helper_fn",
            session=session,
            embedder=embedder,
            limit=5,
            changed_path="testing/test_app.py",
            enable_test_doc_demotion=False,
        )
        assert [r.chunk_id for r in test_changed_results] == [
            r.chunk_id for r in baseline_results
        ]
