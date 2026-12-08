"""Batch runner.

    python -m src.run --input data/batch_threads.json --output results.jsonl

This is the contract reviewers will run against a thread file you have never
seen, so keep ``--input`` and ``--output`` working. It loads threads, builds the
client and the docs index, hands everything to ``src.pipeline.run_batch``,
writes one JSON object per thread to the output file, and prints what the run
cost.
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys
import time

from .docs import load_docs
from .llm_client import BUDGET_USD, PRICE_PER_CALL, LLMClient
from .pipeline import run_batch

ROOT = pathlib.Path(__file__).resolve().parent.parent
WALL_CLOCK_TARGET_S = 600

ACTIONS = (
    "answer",
    "escalate_human",
    "escalate_contested",
    "close_resolved",
    "abstain",
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="python -m src.run", description=__doc__)
    ap.add_argument("--input", type=pathlib.Path, default=ROOT / "data" / "batch_threads.json")
    ap.add_argument("--output", type=pathlib.Path, default=ROOT / "results.jsonl")
    ap.add_argument("--docs", type=pathlib.Path, default=ROOT / "docs")
    ap.add_argument("--logs", type=pathlib.Path, default=ROOT / "logs")
    ap.add_argument("--limit", type=int, default=None, help="process only the first N threads")
    ap.add_argument("--mock", action="store_true", help="force the offline mock backend")
    return ap.parse_args(argv)


class RunLogger:
    """Appends one JSON object per record to ``logs/run-<timestamp>.jsonl``."""

    def __init__(self, logs_dir: pathlib.Path) -> None:
        logs_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%dT%H%M%S")
        self.path = logs_dir / f"run-{stamp}.jsonl"
        self._fh = self.path.open("w", encoding="utf-8")
        self.count = 0

    def __call__(self, record: dict) -> None:
        record.setdefault("ts", time.time())
        self._fh.write(json.dumps(record, default=str) + "\n")
        self._fh.flush()
        self.count += 1

    def close(self) -> None:
        self._fh.close()


def validate(results: list[dict], threads: list[dict]) -> list[str]:
    """Check the results file against the contract before anyone scores it."""
    problems = []
    seen = {r.get("id") for r in results}
    missing = [t["id"] for t in threads if t["id"] not in seen]
    if missing:
        problems.append(f"{len(missing)} thread(s) missing from results: {missing[:5]}")
    for r in results:
        action = r.get("action")
        if action not in ACTIONS:
            problems.append(f"{r.get('id')}: action {action!r} is not one of {ACTIONS}")
        if action == "answer" and not (r.get("answer") or "").strip():
            problems.append(f"{r.get('id')}: action 'answer' with an empty answer")
        if action == "escalate_contested" and not (r.get("summary") or "").strip():
            problems.append(f"{r.get('id')}: action 'escalate_contested' with an empty summary")
    return problems


def _table(title: str, columns: list[str], rows: list[list[str]]) -> bool:
    """Render with rich when it's installed; report whether it did."""
    try:
        from rich.console import Console
        from rich.table import Table
    except ImportError:
        return False
    table = Table(title=title, title_justify="left")
    for i, column in enumerate(columns):
        table.add_column(column, justify="left" if i == 0 else "right")
    for row in rows:
        table.add_row(*row)
    Console().print(table)
    return True


def print_report(results: list[dict], client: LLMClient, elapsed: float, log_path: pathlib.Path) -> None:
    counts = collections.Counter(r.get("action") for r in results)
    cost = client.cost
    width = max(len(a) for a in ACTIONS) + 2

    action_rows = [[a, str(counts.get(a, 0))] for a in ACTIONS]
    action_rows += [
        [f"{k} (invalid)", str(v)] for k, v in counts.items() if k not in ACTIONS
    ]
    action_rows.append(["total", str(len(results))])
    cost_rows = [
        [tier, str(n), f"${PRICE_PER_CALL[tier] * n:.4f}"]
        for tier, n in cost.calls.items()
    ]
    verdict = "within budget" if cost.spend <= BUDGET_USD else "OVER BUDGET"
    cost_rows.append(["spend", str(cost.total_calls), f"${cost.spend:.4f}  {verdict}"])
    if cost.failures:
        cost_rows.append(["failed calls (charged)", str(cost.failures), ""])
    if cost.refused:
        cost_rows.append(["refused by budget (not made)", str(cost.refused), ""])

    if _table("Actions", ["action", "threads"], action_rows) and _table(
        f"Cost - fictional flat per-call pricing, budget ${BUDGET_USD:.2f}",
        ["tier", "calls", "spend"],
        cost_rows,
    ):
        pace = "within target" if elapsed <= WALL_CLOCK_TARGET_S else "OVER TARGET"
        print(f"Wall clock  {elapsed:.1f}s   (target {WALL_CLOCK_TARGET_S}s - {pace})")
        print(f"Backend     {client.describe()}")
        print(f"Logs        {log_path}")
        return

    print("\nActions")
    print("-" * (width + 8))
    for action in ACTIONS:
        print(f"{action:<{width}} {counts.get(action, 0):>5}")
    other = {k: v for k, v in counts.items() if k not in ACTIONS}
    for action, n in other.items():
        print(f"{str(action):<{width}} {n:>5}   <- not a valid action")
    print("-" * (width + 8))
    print(f"{'total':<{width}} {len(results):>5}")

    print("\nCost (fictional flat per-call pricing)")
    print("-" * (width + 26))
    for tier, n in cost.calls.items():
        print(f"{tier:<{width}} {n:>5} calls   ${PRICE_PER_CALL[tier] * n:>7.4f}")
    print("-" * (width + 26))
    verdict = "within budget" if cost.spend <= BUDGET_USD else "OVER BUDGET"
    print(f"{'spend':<{width}} {cost.total_calls:>5} calls   ${cost.spend:>7.4f}"
          f"   (budget ${BUDGET_USD:.2f} - {verdict})")
    if cost.failures:
        print(f"{'failed calls':<{width}} {cost.failures:>5}   (charged anyway)")
    if cost.refused:
        print(f"{'refused by budget':<{width}} {cost.refused:>5}   (not made, not charged)")

    pace = "within target" if elapsed <= WALL_CLOCK_TARGET_S else "OVER TARGET"
    print(f"\nWall clock  {elapsed:.1f}s   (target {WALL_CLOCK_TARGET_S}s - {pace})")
    print(f"Backend     {client.describe()}")
    print(f"Logs        {log_path}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    threads = json.loads(args.input.read_text(encoding="utf-8"))
    if args.limit:
        threads = threads[: args.limit]
    docs = load_docs(args.docs)
    if not docs:
        print(f"no docs found under {args.docs}", file=sys.stderr)
        return 2

    client = LLMClient(use_mock=True if args.mock else None)
    logger = RunLogger(args.logs)

    print(f"{len(threads)} threads, {len(docs)} doc chunks, {client.describe()}")
    started = time.monotonic()
    try:
        results = run_batch(threads, client, docs, logger)
    finally:
        logger.close()
    elapsed = time.monotonic() - started

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fh:
        for record in results:
            fh.write(json.dumps(record) + "\n")

    print_report(results, client, elapsed, logger.path)

    problems = validate(results, threads)
    if problems:
        print("\nContract problems (reviewers run this same check):")
        for p in problems:
            print(f"  - {p}")
        return 1
    print(f"\nWrote {len(results)} results to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
