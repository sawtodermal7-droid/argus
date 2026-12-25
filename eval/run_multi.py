"""eval/run_multi.py — Run every eval case N times with and without retrieval.

Usage:
    python -m eval.run_multi --db-url postgresql+asyncpg://argus:argus@localhost:5432/argus --runs 3

Outputs:
    eval/results.multi.json  — full per-run data
    prints a comparison table to stdout
"""
import argparse
import asyncio
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from statistics import mean
from typing import Any, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy.ext.asyncio import AsyncSession

from argus.config import get_settings
from argus.db.models import Base
from argus.db.session import create_engine_and_sessionmaker
from argus.indexing.embeddings import FastEmbedEmbedder, FakeEmbedder
from argus.review.llm import GroqClient
from argus.review.rate_limit import FakeRateLimiter

# Re-use helpers from run_eval
import importlib.util

_spec = importlib.util.spec_from_file_location(
    "run_eval", str(Path(__file__).parent / "run_eval.py")
)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

evaluate_case = _mod.evaluate_case
SleepRateLimiter = _mod.SleepRateLimiter


async def run_all_cases(
    cases_dir: Path,
    session: Optional[AsyncSession],
    embedder,
    llm,
    rate_limiter,
    label: str,
) -> list[dict[str, Any]]:
    """Run every case once and return list of result dicts."""
    case_dirs = sorted([p for p in cases_dir.iterdir() if p.is_dir()])
    results = []
    for i, case_path in enumerate(case_dirs, 1):
        print(f"  [{label}] [{i}/{len(case_dirs)}] {case_path.name}...", end=" ", flush=True)
        try:
            res = await evaluate_case(
                case_dir=case_path,
                session=session,
                embedder=embedder,
                llm=llm,
                rate_limiter=rate_limiter,
            )
            results.append(res)
            print(f"caught={res['caught']}/{res['total_planted']} fp={res['false_positives']} {res['latency_sec']}s")
        except Exception as exc:
            print(f"FAILED: {exc}")
            results.append({
                "case": case_path.name, "total_planted": 0,
                "caught": 0, "missed": 0, "false_positives": 0,
                "precision": 0.0, "recall": 0.0, "latency_sec": 0.0,
                "comments": [], "summary": f"ERROR: {exc}", "matches": [],
            })
    return results


def aggregate(runs: list[list[dict]]) -> dict[str, dict]:
    """Aggregate N runs per case into mean/min/max."""
    if not runs:
        return {}
    case_names = [r["case"] for r in runs[0]]
    agg = {}
    for name in case_names:
        per_run = [
            next(r for r in run if r["case"] == name)
            for run in runs
        ]
        caught_vals = [r["caught"] for r in per_run]
        fp_vals = [r["false_positives"] for r in per_run]
        lat_vals = [r["latency_sec"] for r in per_run]
        total_planted = per_run[0]["total_planted"]
        agg[name] = {
            "total_planted": total_planted,
            "caught_mean": round(mean(caught_vals), 2),
            "caught_min": min(caught_vals),
            "caught_max": max(caught_vals),
            "fp_mean": round(mean(fp_vals), 2),
            "fp_min": min(fp_vals),
            "fp_max": max(fp_vals),
            "latency_mean": round(mean(lat_vals), 2),
            "latency_min": min(lat_vals),
            "latency_max": max(lat_vals),
            # Collect all false-positive comments across runs
            "all_false_positive_comments": [
                {"run": run_idx + 1, "file": c["path"], "line": c["line"], "text": c["message"]}
                for run_idx, run in enumerate(runs)
                for r in [next(x for x in run if x["case"] == name)]
                for c in r["comments"]
                if not any(
                    m["comment"]["path"] == c["path"] and m["comment"]["line"] == c["line"]
                    for m in r["matches"]
                )
            ],
        }
    return agg


def print_comparison_table(
    with_agg: dict,
    without_agg: dict,
    n_runs: int,
) -> None:
    cases = list(with_agg.keys())
    print(f"\n{'='*120}")
    print(f"MULTI-RUN COMPARISON  ({n_runs} runs each setting)")
    print(f"{'='*120}")

    # Header
    hdr = f"{'Case':<40} {'Planted':>7}  {'W/ Retr: Caught':>15}  {'FP':>10}  {'Latency':>10}  {'No Retr: Caught':>15}  {'FP':>10}  {'Latency':>10}"
    print(hdr)
    print("-" * 120)

    total_planted = 0
    with_caught_sum = without_caught_sum = with_fp_sum = without_fp_sum = 0.0

    for name in cases:
        w = with_agg.get(name, {})
        wo = without_agg.get(name, {})
        planted = w.get("total_planted", 0)
        total_planted += planted

        wc = f"{w.get('caught_mean',0):.1f} [{w.get('caught_min',0)}-{w.get('caught_max',0)}]"
        wf = f"{w.get('fp_mean',0):.1f} [{w.get('fp_min',0)}-{w.get('fp_max',0)}]"
        wl = f"{w.get('latency_mean',0):.1f}s"
        woc = f"{wo.get('caught_mean',0):.1f} [{wo.get('caught_min',0)}-{wo.get('caught_max',0)}]"
        wof = f"{wo.get('fp_mean',0):.1f} [{wo.get('fp_min',0)}-{wo.get('fp_max',0)}]"
        wol = f"{wo.get('latency_mean',0):.1f}s"

        with_caught_sum += w.get("caught_mean", 0)
        without_caught_sum += wo.get("caught_mean", 0)
        with_fp_sum += w.get("fp_mean", 0)
        without_fp_sum += wo.get("fp_mean", 0)

        row = f"{name:<40} {planted:>7}  {wc:>15}  {wf:>10}  {wl:>10}  {woc:>15}  {wof:>10}  {wol:>10}"
        print(row)

    print("-" * 120)
    print(
        f"{'TOTALS (mean across cases)':<40} {total_planted:>7}  "
        f"{'':>15}  {'':>10}  {'':>10}  {'':>15}  {'':>10}  {'':>10}"
    )
    print(
        f"{'  Avg caught per run':<40} {'':>7}  "
        f"{with_caught_sum/len(cases):>15.2f}  {with_fp_sum/len(cases):>10.2f}  {'':>10}  "
        f"{without_caught_sum/len(cases):>15.2f}  {without_fp_sum/len(cases):>10.2f}  {'':>10}"
    )

    # False positives detail
    print(f"\n{'='*80}")
    print("FALSE POSITIVES (all runs, both settings)")
    print(f"{'='*80}")
    any_fp = False
    for setting_label, agg in [("WITH retrieval", with_agg), ("WITHOUT retrieval", without_agg)]:
        for name, stats in agg.items():
            fps = stats.get("all_false_positive_comments", [])
            if fps:
                any_fp = True
                for fp in fps:
                    print(f"[{setting_label}] [{name}] run={fp['run']}  file={fp['file']}  line={fp['line']}")
                    print(f"  -> {fp['text']}")
    if not any_fp:
        print("No false positives recorded across all runs.")


async def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-run Argus evaluation")
    parser.add_argument("--cases-dir", default="eval/cases")
    parser.add_argument("--db-url", default=None)
    parser.add_argument("--runs", type=int, default=3, help="Number of runs per setting")
    parser.add_argument("--output", default="eval/results.multi.json")
    args = parser.parse_args()

    settings = get_settings()
    groq_key = settings.groq_api_key or os.getenv("GROQ_API_KEY", "")
    if not groq_key or groq_key.startswith("gsk_your") or groq_key.startswith("gsk_fake"):
        print("ERROR: No real GROQ_API_KEY. Aborting.")
        sys.exit(1)

    db_url = args.db_url or settings.database_url
    cases_dir = Path(args.cases_dir)

    # Build shared components
    llm = GroqClient(api_key=groq_key, model=settings.groq_model)
    embedder_with = FastEmbedEmbedder()
    embedder_without = FakeEmbedder()
    rate_limiter = SleepRateLimiter(
        max_requests_per_minute=settings.groq_requests_per_minute,
        max_tokens_per_minute=settings.groq_tokens_per_minute,
    )

    print(f"Model: {settings.groq_model}  |  {args.runs} runs × 2 settings × {len(list(cases_dir.iterdir()))} cases")

    # Connect DB for retrieval runs
    engine = None
    sessionmaker_fn = None
    try:
        engine, sessionmaker_fn = create_engine_and_sessionmaker(db_url)
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        print(f"DB connected: {db_url.split('@')[-1]}")
    except Exception as exc:
        print(f"Notice: Primary DB unavailable ({exc}). Using SQLite index for hybrid retrieval.")
        sqlite_url = "sqlite+aiosqlite:///eval/eval_index.db"
        engine, sessionmaker_fn = create_engine_and_sessionmaker(sqlite_url)
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        print(f"SQLite DB initialized: {sqlite_url}")

    # ---- Runs WITH retrieval ----
    runs_with: list[list[dict]] = []
    for run_idx in range(args.runs):
        print(f"\n--- WITH RETRIEVAL  run {run_idx+1}/{args.runs} ---")
        session = sessionmaker_fn() if sessionmaker_fn else None
        results = await run_all_cases(
            cases_dir=cases_dir,
            session=session,
            embedder=embedder_with,
            llm=llm,
            rate_limiter=rate_limiter,
            label=f"WITH run{run_idx+1}",
        )
        if session:
            await session.close()
        runs_with.append(results)

    # ---- Runs WITHOUT retrieval ----
    runs_without: list[list[dict]] = []
    for run_idx in range(args.runs):
        print(f"\n--- WITHOUT RETRIEVAL  run {run_idx+1}/{args.runs} ---")
        results = await run_all_cases(
            cases_dir=cases_dir,
            session=None,
            embedder=embedder_without,
            llm=llm,
            rate_limiter=rate_limiter,
            label=f"NO-RETR run{run_idx+1}",
        )
        runs_without.append(results)

    if engine:
        await engine.dispose()

    with_agg = aggregate(runs_with)
    without_agg = aggregate(runs_without)

    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "eval_date": time.strftime("%Y-%m-%d", time.gmtime()),
        "model": settings.groq_model,
        "n_runs": args.runs,
        "with_retrieval": {
            "runs": runs_with,
            "aggregated": with_agg,
        },
        "without_retrieval": {
            "runs": runs_without,
            "aggregated": without_agg,
        },
    }

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nFull data saved to {args.output}")

    print_comparison_table(with_agg, without_agg, args.runs)


if __name__ == "__main__":
    asyncio.run(main())
