"""Stage 1: normalise raw threads for analysis. No classification, no model calls.

Every entry in a thread's ``comments`` list comes out the other side, however
broken it is. Values are copied verbatim; problems are recorded in ``issues``
instead of being repaired or dropped.

``position`` is the comment's 0-based index in the *input* list, so it stays a
stable reference after sorting.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone


def _issue(code: str, field: str, position: int | None = None, value: object = None) -> dict:
    return {"code": code, "field": field, "position": position, "value": value}


def _check_text(source: dict, field: str, position: int | None = None) -> list[dict]:
    value = source.get(field)
    if value is None:
        return [_issue("missing", field, position)]
    if not isinstance(value, str):
        return [_issue("wrong_type", field, position, value)]
    if not value.strip():
        return [_issue("blank", field, position, value)]
    return []


def _parse_ts(ts: object) -> tuple[datetime | None, str | None]:
    """``(aware datetime or None, issue code or None)`` for an ISO-8601 string."""
    if ts is None:
        return None, "missing"
    if not isinstance(ts, str):
        return None, "wrong_type"
    try:
        when = datetime.fromisoformat(ts.strip().replace("Z", "+00:00"))
    except ValueError:
        return None, "unparseable"
    if when.tzinfo is None:
        # Still usable for ordering, but the UTC assumption should be visible.
        return when.replace(tzinfo=timezone.utc), "no_timezone_assumed_utc"
    return when, None


def prepare_thread(thread: object) -> dict:
    """One prepared record.

    ``comments`` is chronological. Equal timestamps keep input order. Comments
    with no usable timestamp can't be placed in time, so they go last, in input
    order, and each is listed in ``issues``.
    """
    issues: list[dict] = []
    if not isinstance(thread, dict):
        issues.append(_issue("wrong_type", "thread", value=thread))
        thread = {}

    issues += _check_text(thread, "id")
    issues += _check_text(thread, "title")

    raw_comments = thread.get("comments")
    if raw_comments is None:
        issues.append(_issue("missing", "comments"))
        raw_comments = []
    elif not isinstance(raw_comments, list):
        issues.append(_issue("wrong_type", "comments", value=raw_comments))
        raw_comments = []
    elif not raw_comments:
        issues.append(_issue("empty", "comments"))

    keyed = []
    for position, raw in enumerate(raw_comments):
        comment = raw if isinstance(raw, dict) else {}
        record = {
            "position": position,
            "author": comment.get("author"),
            "ts": comment.get("ts"),
            "body": comment.get("body"),
        }
        if not isinstance(raw, dict):
            record["raw"] = raw
            issues.append(_issue("wrong_type", "comment", position, raw))
            when = None
        else:
            issues += _check_text(comment, "author", position)
            issues += _check_text(comment, "body", position)
            when, problem = _parse_ts(comment.get("ts"))
            if problem:
                issues.append(_issue(problem, "ts", position, comment.get("ts")))
        keyed.append((when, record))

    keyed.sort(key=lambda k: (k[0] is None, k[0] or datetime.min.replace(tzinfo=timezone.utc)))

    return {
        "id": thread.get("id"),
        "title": thread.get("title"),
        "comment_count": len(raw_comments),
        "comments": [record for _, record in keyed],
        "issues": issues,
    }


def prepare_threads(threads: list) -> list[dict]:
    """Prepare a batch, in input order. Also flags IDs shared between threads."""
    prepared = [prepare_thread(t) for t in threads]
    seen = Counter(p["id"] for p in prepared if isinstance(p["id"], str))
    for p in prepared:
        if isinstance(p["id"], str) and seen[p["id"]] > 1:
            p["issues"].append(_issue("duplicate", "id", value=p["id"]))
    return prepared
