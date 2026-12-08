"""Your pipeline. This file is a stub — the shape of the contract, nothing more.

``run_batch`` is what ``src/run.py`` calls, and it's handed the whole batch at
once on purpose: deciding what to do across threads (cluster the duplicates?
triage cheaply, then spend on the ones that need it?) is most of the interesting
work, and you can't do it one thread at a time.

Right now it abstains on everything. That's a legal run: it costs $0.00 and
scores 0. It's the honest floor — a system that does nothing beats a system that
guesses. Your job is to get above it without going below it, which is a more
interesting problem than it sounds.

Everything here is yours. Add modules, change the internals, ignore the helpers.
The only thing worth keeping is ``run_batch``'s signature and the shape of what
it returns.
"""

from __future__ import annotations

from collections.abc import Callable

from .docs import Chunk
from .llm_client import LLMClient
from .prepare import prepare_threads
from .route import route_thread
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
    # Stages 1-3: prepare, classify intent and status, select the next evidence
    # check. None picks an action yet, so every thread still abstains.
    prepared = prepare_threads(threads)
    triaged = triage_threads(prepared, client)

    results = []
    for thread, prep, triage in zip(threads, prepared, triaged):
        results.append(decision(thread["id"], "abstain"))
        routed = route_thread(prep, triage)
        log({
            "thread_id": thread["id"],
            "action": "abstain",
            "comment_count": prep["comment_count"],
            "data_issues": prep["issues"],
            "intent": triage["intent"],
            "status": triage["status"],
            "triage_failure": triage["failure"],
            "route": routed["route"],
            "route_reason": routed["reason"],
            "supporting_comments": routed["supporting_comments"],
            "conflicting_claims": routed["conflicting_claims"],
            # Citations are only structurally validated; nothing has judged them.
            "citation_support": "not_verified",
        })
    return results
