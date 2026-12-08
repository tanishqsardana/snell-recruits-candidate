"""Stage 3: pick the next evidence check for each intent/status pair.

Pure rules: no retrieval, no model calls, no final action. The comment positions
and conflicting claims are the ones stage two gave. Positions are checked to
exist, not to support anything, so the next check still has to read them.
"""

from __future__ import annotations

INSUFFICIENT = "insufficient_evidence"
CONFIRM_RESOLUTION = "confirm_resolution"
CONFIRM_PERSON_NEEDED = "confirm_person_needed"
CONFIRM_ESCALATION = "confirm_engineering_escalation"
RETRIEVE_DOCS = "retrieve_docs"


def _select(intent: str | None, status: str | None) -> tuple[str, str]:
    """``(route, reason)``. Order matters: the first matching rule wins."""
    if intent is None or status is None:
        return INSUFFICIENT, "No validated intent and status from stage two."
    if intent == "unclear_request" or status == "unclear":
        return INSUFFICIENT, "Intent or status is unclear."
    if status == "resolved":
        return CONFIRM_RESOLUTION, "Marked resolved: check for a confirmed solution and no later reopening."
    if intent == "person_dependent_request":
        return CONFIRM_PERSON_NEEDED, "Check that a request requiring a person is still outstanding."
    if intent == "bug_investigation" and status in ("unresolved", "disputed"):
        return CONFIRM_ESCALATION, (
            f"Bug marked {status}: check for concrete observations, attempted fixes "
            "and remaining issues."
        )
    reason = f"{intent} marked {status}: look for an answer in the docs."
    if status == "disputed":
        reason += " Conflicting claims need checking."
    return RETRIEVE_DOCS, reason


def route_thread(prepared: dict, triage: dict) -> dict:
    """``{"id", "route", "reason", "supporting_comments", "conflicting_claims"}``."""
    route, reason = _select(triage["intent"], triage["status"])
    return {
        "id": prepared["id"],
        "route": route,
        "reason": reason,
        "supporting_comments": triage["status_evidence"] or [],
        "conflicting_claims": triage["conflicts"] or [],
    }
