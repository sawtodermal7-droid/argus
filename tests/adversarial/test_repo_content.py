"""Adversarial repository content tests against real PostgreSQL."""

import json
import httpx
import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from argus.db.models import CodeChunk
from argus.github.client import GitHubClient
from argus.github.diff import filter_reviewable_files
from argus.indexing.embeddings import FakeEmbedder
from argus.indexing.indexer import index_repo_commit
from argus.indexing.repo_files import extract_repo_files
from argus.indexing.search import build_fts_or_query, hybrid_search
from argus.review.graph import extract_query_from_diff
from tests.adversarial.conftest import RecordingGitHubClient, make_tarball


@pytest.mark.asyncio
async def test_index_file_with_null_bytes_on_postgres(
    adv_pg_db: tuple[AsyncEngine, async_sessionmaker[AsyncSession]],
) -> None:
    """A UTF-8 .py file containing NUL (\\x00) bytes must not crash Postgres indexing."""
    _, sessionmaker = adv_pg_db
    tarball = make_tarball(
        {
            "app/has_nul.py": b"def f():\n    return 'a\x00b'\n",
            "app/clean.py": b"def g():\n    return 1\n",
        }
    )
    gh = RecordingGitHubClient(tarball=tarball)
    async with sessionmaker() as session:
        count = await index_repo_commit(
            repo="octocat/nul-bytes",
            commit_sha="1" * 40,
            session=session,
            github_client=gh,  # type: ignore[arg-type]
            embedder=FakeEmbedder(),
        )
    assert count >= 1


def test_repo_files_non_utf8_binary_empty_corrupt_huge_and_over_500() -> None:
    files: dict[str, bytes] = {
        "app/non_utf8.py": b"\xff\xfe\x80invalid",
        "app/image.png": b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR",
        "app/empty.py": b"",
        "app/huge.py": b"x = 1\n" * 20_000,  # 120 KB > 100 KB cap
    }
    for i in range(550):
        files[f"pkg/mod_{i:04d}.py"] = f"def fn_{i}():\n    return {i}\n".encode()

    tarball = make_tarball(files)
    extracted = list(extract_repo_files(tarball, max_file_size=100_000, max_files=500))
    paths = [p for p, _ in extracted]

    assert "app/non_utf8.py" not in paths
    assert "app/image.png" not in paths
    assert "app/huge.py" not in paths
    assert len(extracted) == 500

    assert list(extract_repo_files(b"")) == []
    assert list(extract_repo_files(b"not a valid tarball")) == []


@pytest.mark.asyncio
async def test_github_client_over_100_changed_files_pagination() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        page = request.url.params.get("page", "1")
        if page == "1":
            items = [
                {"filename": f"src/f_{i}.py", "status": "modified", "patch": "@@ -1 +1 @@\n+x"}
                for i in range(100)
            ]
            return httpx.Response(200, json=items)
        if page == "2":
            items = [
                {"filename": f"src/f_{i}.py", "status": "modified", "patch": "@@ -1 +1 @@\n+x"}
                for i in range(100, 150)
            ]
            return httpx.Response(200, json=items)
        return httpx.Response(200, json=[])

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url="https://api.github.com"
    ) as http:
        client = GitHubClient(token="ghs_test", client=http)
        files = await client.get_pull_request_files("octocat/big-pr", 1)
    assert len(files) == 150


def test_diff_filter_renames_and_deletions() -> None:
    files = [
        {"filename": "app/new_name.py", "status": "renamed", "patch": "@@ -1 +1 @@\n+x = 1"},
        {"filename": "app/pure_rename.py", "status": "renamed", "patch": None},
        {"filename": "app/deleted.py", "status": "removed", "patch": "@@ -1 +0,0 @@\n-x = 1"},
        {"filename": "app/empty_patch.py", "status": "modified", "patch": "   \n"},
    ]
    kept = filter_reviewable_files(files)
    assert [f["filename"] for f in kept] == ["app/new_name.py"]


@pytest.mark.asyncio
async def test_hybrid_search_fts_or_matching_ranking_and_symbol_safety_on_postgres(
    adv_pg_db: tuple[AsyncEngine, async_sessionmaker[AsyncSession]],
) -> None:
    """FTS matches ANY extracted identifier, ranks multi-term matches first, and ignores code symbols.

    With plainto_tsquery (AND semantics), a realistic diff query containing a new symbol or
    filename not present in the target chunk returns 0 FTS matches, so identical-embedding
    chunks cannot be distinguished by FTS.
    """
    _, sessionmaker = adv_pg_db
    repo = "octocat/fts-or-test"
    sha = "a" * 40
    embedder = FakeEmbedder()
    # Give all chunks the exact same embedding so vector cosine distance ties and FTS ranking decides.
    shared_vec = [0.1] * 384

    async with sessionmaker() as session:
        session.add_all(
            [
                CodeChunk(
                    repo_full_name=repo,
                    commit_sha=sha,
                    path="app/unrelated.py",
                    start_line=1,
                    end_line=5,
                    content="def health():\n    return {'ok': True}\n",
                    embedding=shared_vec,
                ),
                CodeChunk(
                    repo_full_name=repo,
                    commit_sha=sha,
                    path="app/partial.py",
                    start_line=1,
                    end_line=5,
                    content="def helper():\n    return sanitize_html\n",
                    embedding=shared_vec,
                ),
                CodeChunk(
                    repo_full_name=repo,
                    commit_sha=sha,
                    path="app/sanitizer.py",
                    start_line=1,
                    end_line=10,
                    content=(
                        "def sanitize_html(text: str) -> str:\n"
                        "    # Always call sanitize_html before insert_comment\n"
                        "    return text.replace('<', '&lt;')\n"
                    ),
                    embedding=shared_vec,
                ),
            ]
        )
        await session.commit()

        # Realistic diff query: includes symbols present in sanitizer.py AND diff-only symbols
        # (comments_view) plus code punctuation that would break raw to_tsquery.
        patch = (
            "--- a/app/comments.py\n"
            "+++ b/app/comments.py\n"
            "@@ -10,2 +10,4 @@\n"
            "+def comments_view(raw_text: str):\n"
            "+    # foo.bar() & | ! () [] {} : * ' \"\n"
            "+    return insert_comment(sanitize_html(raw_text))\n"
        )
        query = extract_query_from_diff("app/comments.py", patch)
        # Also append raw code-symbol noise directly to verify build_fts_or_query safety.
        noisy_query = f"{query} foo.bar() & | ! () [] {{}} : * ' \""

        # Verify FTS directly: matches ANY term, excludes unrelated.py, and ranks sanitizer.py #1.
        from sqlalchemy import func, select
        or_q = build_fts_or_query(noisy_query)
        ts_query = func.to_tsquery("simple", or_q)
        fts_rows = (
            await session.scalars(
                select(CodeChunk)
                .where(
                    CodeChunk.repo_full_name == repo,
                    CodeChunk.commit_sha == sha,
                    CodeChunk.tsv.op("@@")(ts_query),
                )
                .order_by(func.ts_rank(CodeChunk.tsv, ts_query).desc())
            )
        ).all()
        assert [r.path for r in fts_rows] == ["app/sanitizer.py", "app/partial.py"]

        results = await hybrid_search(
            repo=repo,
            commit_sha=sha,
            query=noisy_query,
            session=session,
            embedder=embedder,
            limit=5,
        )
        assert len(results) == 3
        # sanitizer.py gets vec rank 3 (1/63) + fts rank 1 (1/61) > unrelated.py (1/61 + 0).
        assert results[0].path == "app/sanitizer.py"

        # Pure punctuation query must not trigger a tsquery syntax error.
        assert build_fts_or_query("() [] {} ! | & : ' \" *") == ""
        punct_results = await hybrid_search(
            repo=repo,
            commit_sha=sha,
            query="() [] {} ! | & : ' \" *",
            session=session,
            embedder=embedder,
            limit=5,
        )
        assert len(punct_results) == 3
