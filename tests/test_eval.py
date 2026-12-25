"""Unit tests for Stage 6 evaluation logic and matching functions."""

import json
from pathlib import Path
import pytest

from eval.run_eval import (
    build_tarball_bytes,
    evaluate_case,
    match_comments_to_planted,
    parse_unified_patch,
)
from argus.indexing.embeddings import FakeEmbedder
from argus.review.llm import FakeGroqClient
from argus.review.rate_limit import FakeRateLimiter


def test_parse_unified_patch() -> None:
    patch = """diff --git a/app/db.py b/app/db.py
--- a/app/db.py
+++ b/app/db.py
@@ -10,3 +10,5 @@ def get_user():
     pass
+def new_func():
+    pass
"""
    files = parse_unified_patch(patch)
    assert len(files) == 1
    assert files[0]["filename"] == "app/db.py"
    assert "new_func" in files[0]["patch"]


def test_match_comments_to_planted_within_range() -> None:
    planted = [
        {"path": "app/db.py", "start_line": 20, "end_line": 25, "type": "sql_injection"}
    ]
    # Comment on line 22 (inside range) -> caught
    comments = [{"path": "app/db.py", "line": 22, "severity": "critical", "message": "SQLi"}]
    caught, missed, fp, matches = match_comments_to_planted(comments, planted)
    assert caught == 1
    assert missed == 0
    assert fp == 0
    assert len(matches) == 1

    # Comment on line 18 (within 3 lines of start_line=20) -> caught
    comments_near = [{"path": "app/db.py", "line": 18, "severity": "high", "message": "SQLi"}]
    c, m, f, _ = match_comments_to_planted(comments_near, planted)
    assert c == 1
    assert m == 0
    assert f == 0

    # Comment on line 29 (more than 3 lines away from end_line=25) -> FP, bug missed
    comments_far = [{"path": "app/db.py", "line": 30, "severity": "high", "message": "Other"}]
    c, m, f, _ = match_comments_to_planted(comments_far, planted)
    assert c == 0
    assert m == 1
    assert f == 1


def test_match_clean_case_false_positives() -> None:
    planted = []  # Clean case
    comments = [{"path": "app/calc.py", "line": 10, "severity": "low", "message": "Unnecessary"}]
    caught, missed, fp, matches = match_comments_to_planted(comments, planted)
    assert caught == 0
    assert missed == 0
    assert fp == 1


@pytest.mark.asyncio
async def test_evaluate_case_with_fake_llm() -> None:
    case_dir = Path("eval/cases/case_01_sql_injection")
    canned_response = json.dumps({
        "comments": [
            {
                "path": "app/db.py",
                "line": 25,
                "severity": "critical",
                "message": "Raw SQL concatenation enables SQL injection.",
            }
        ]
    })
    llm = FakeGroqClient(responses=[canned_response])
    res = await evaluate_case(
        case_dir=case_dir,
        session=None,
        embedder=FakeEmbedder(),
        llm=llm,
        rate_limiter=FakeRateLimiter(),
    )
    assert res["case"] == "case_01_sql_injection"
    assert res["total_planted"] == 1
    assert res["caught"] == 1
    assert res["missed"] == 0
    assert res["false_positives"] == 0
    assert res["precision"] == 1.0
    assert res["recall"] == 1.0


def test_run_eval_refuses_without_key_and_without_simulate(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Without a valid GROQ_API_KEY and without --simulate, run_eval exits with code 1."""
    import sys
    from eval.run_eval import main

    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.setattr(sys, "argv", ["run_eval.py", "--cases-dir", "eval/cases"])

    with pytest.raises(SystemExit) as exc:
        import asyncio
        asyncio.run(main())
    assert exc.value.code == 1


def test_run_eval_simulate_mode_writes_simulated_json(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """In --simulate mode, run_eval writes to results.simulated.json and labels output as simulated."""
    import sys
    from eval.run_eval import main

    sim_out = tmp_path / "results.simulated.json"
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_eval.py",
            "--cases-dir",
            "eval/cases",
            "--simulate",
            "--output",
            str(sim_out),
            "--delay",
            "0",
        ],
    )

    import asyncio
    asyncio.run(main())

    assert sim_out.exists()
    data = json.loads(sim_out.read_text(encoding="utf-8"))
    assert data["is_simulated"] is True
    assert data["disclaimer"] == "SIMULATED, NOT REAL"

