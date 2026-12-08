"""The pipeline.

``run_batch`` is what ``src/run.py`` calls, and it's handed the whole batch at
once on purpose: deciding what to do across threads (cluster the duplicates?
triage cheaply, then spend on the ones that need it?) is most of the interesting
work, and you can't do it one thread at a time.

Four stages: prepare (``prepare.py``), triage (``triage.py``), pick an evidence
check (``route.py``), then run that check against the comments (``check.py``) or
the docs snapshot (``answer.py``). A thread gets a final action only when its
check passes. Everything else abstains, which scores 0 rather than -3, and the
log records why.

Everything here is yours. Add modules, change the internals, ignore the helpers.
The only thing worth keeping is ``run_batch``'s signature and the shape of what
it returns.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

from . import answer, check, llm_client, triage as triage_stage
from .answer import answer_from_docs
from .check import CHECKS, check_thread, outcome
from .docs import Chunk
from .llm_client import LLMClient
from .prepare import prepare_threads
from .route import RETRIEVE_DOCS, route_thread
from .triage import triage_threads

#: The five actions. Exactly one per thread.
ACTIONS = (
    "answer",              # a grounded reply, from the docs snapshot
    "escalate_human",      # needs a person, not an answer
    "escalate_contested",  # unresolved bug thread; summarise the conflict
    "close_resolved",      # the thread already contains its answer
    "abstain",             # answerable in principle, not from these docs
)


def decision(
    thread_id: str,
    action: str,
    answer: str | None = None,
    summary: str | None = None,
) -> dict:
    """One line of ``results.jsonl``.

    ``answer`` carries the reply on the ``answer`` lane. ``summary`` carries the
    conflict summary on the ``escalate_contested`` lane. Both stay ``None``
    where the action doesn't call for them.
    """
    return {"id": thread_id, "action": action, "answer": answer, "summary": summary}


def config_id(client: LLMClient) -> str:
    """Fingerprint of every prompt and setting that shapes a decision.

    Two runs with the same id used the same prompts, models, prices, budget,
    retry count and thresholds, so their logs can be compared as like for like.
    """
    settings = {
        "prompts": [
            triage_stage.SYSTEM, check.RESOLUTION_SYSTEM, check.PERSON_SYSTEM,
            check.ESCALATION_SYSTEM, answer.DRAFT_SYSTEM, answer.AUDIT_SYSTEM,
        ],
        "models": llm_client.MODELS,
        "prices": llm_client.PRICE_PER_CALL,
        "budget": client.cost.limit,
        "max_retries": client.max_retries,
        "top_k": answer.TOP_K,
        "min_quote_chars": check.MIN_QUOTE_CHARS,
        "mock": client.mock,
    }
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:12]


def run_batch(
    threads: list[dict],
    client: LLMClient,
    docs: list[Chunk],
    log: Callable[[dict], None],
) -> list[dict]:
    """Process the batch. One ``decision`` per thread, in any order.

    Args:
        threads: ``[{"id", "title", "comments": [{"author", "body", "ts"}]}]``.
        client: two tiers, ``client.fast(prompt)`` and ``client.smart(prompt)``.
            Every call is charged, so the interesting question is which threads
            deserve which tier — and which deserve no call at all.
        docs: the snapshot, pre-chunked. ``src/docs.py`` has a TF-IDF search
            over it (``tfidf_search``, returns scores) if you want a starting point.
        log: call it with a dict, once per thread, to append a record to
            ``logs/``. The schema is yours to design — see the README.

    Returns:
        A list of ``decision`` dicts, one per thread.
    """
    # Stages 1-3: prepare, classify intent and status, select the evidence check.
    prepared = prepare_threads(threads)
    triaged = triage_threads(prepared, client)
    routed = [route_thread(p, t) for p, t in zip(prepared, triaged)]

    # Stage 4: run the check against the source evidence. Only a pass acts.
    def run_check(item: tuple[dict, dict, dict]) -> dict:
        prep, triage, route = item
        failure = triage["failure"]
        if failure and failure["kind"] == "budget_exhausted":
            return outcome(route["route"], abstain="budget_exhausted", reason=failure["error"])
        try:
            if route["route"] in CHECKS:
                return check_thread(prep, triage, route, client)
            if route["route"] == RETRIEVE_DOCS:
                return answer_from_docs(prep, docs, client)
            return outcome(route["route"], abstain="no_check_selected", reason=route["reason"])
        except Exception as exc:  # noqa: BLE001 - one thread must not sink the batch
            return outcome(route["route"], abstain="check_crashed", reason=f"{type(exc).__name__}: {exc}")

    with ThreadPoolExecutor(max_workers=5) as pool:
        outcomes = list(pool.map(run_check, zip(prepared, triaged, routed)))

    config = config_id(client)
    results = []
    for thread, prep, triage, route, out in zip(threads, prepared, triaged, routed, outcomes):
        thread_id = thread.get("id") if isinstance(thread, dict) else None
        results.append(decision(thread_id, out["action"], out["answer"], out["summary"]))
        log({
            "thread_id": thread_id,
            # Same id = same prompts, models, budget and thresholds.
            "config_id": config,
            "action": out["action"],
            "comment_count": prep["comment_count"],
            "data_issues": prep["issues"],
            # Stage 2: labels, unverified.
            "intent": triage["intent"],
            "status": triage["status"],
            "triage_failure": triage["failure"],
            # Stage 3: which check, and the pointers triage gave it.
            "route": route["route"],
            "route_reason": route["reason"],
            "supporting_comments": route["supporting_comments"],
            "conflicting_claims": route["conflicting_claims"],
            # Stage 4: what the check found in the source, and why it did or didn't act.
            "check_passed": out["abstain"] is None,
            "abstain_code": out["abstain"],
            "check_reason": out["reason"],
            # Quotes confirmed word for word in the comment or passage they cite,
            # each with where it sits (comment position or docs file and lines,
            # character offsets) and the text around it.
            "evidence": out["evidence"],
            "findings": out["findings"],
            "check_failure": out["failure"],
            # Calls made for this thread, not attempts: a retry is not counted
            # here, and a call the budget refused was never made.
            "calls": {
                "triage": 0 if (triage["failure"] or {}).get("kind") == "budget_exhausted" else 1,
                "check": out["calls"],
            },
            "answer": out["answer"],
            "summary": out["summary"],
        })
    return results
