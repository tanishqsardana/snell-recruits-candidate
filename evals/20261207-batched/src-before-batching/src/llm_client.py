"""Two-tier LLM client with a cost tracker and an offline mock.

Pricing here is a **fiction for this exercise**: a flat charge per call,
regardless of token count. Fast tier $0.001/call, smart tier $0.01/call. Real
pricing is per token; we use a flat per-call price so that the only cost lever
is *how many calls you make and on which tier*, which is the thing being
evaluated.

Set ``USE_MOCK=true`` (or leave ``ANTHROPIC_API_KEY`` unset) to run offline. The
mock is deterministic and deliberately unintelligent — see ``MockBackend``.

The batch budget is enforced here, not just reported: every attempt, retries
included, is charged before it is made and refused if it would take spend past
the limit. ``LLMClient.reserve`` sets budget aside for a sequence of calls that
has to finish once started.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field

FAST = "fast"
SMART = "smart"

MODELS = {
    FAST: "claude-haiku-4-5-20251001",
    SMART: "claude-sonnet-5",
}

PRICE_PER_CALL = {
    FAST: 0.001,
    SMART: 0.010,
}

#: Total a batch may spend. An attempt that would pass it is not made.
BUDGET_USD = 0.15
_EPS = 1e-9  # prices are float sums; don't refuse a call over rounding


class LLMError(RuntimeError):
    """Raised when a call fails after retries."""


class BudgetExceeded(LLMError):
    """Raised instead of making an attempt the budget cannot cover."""


@dataclass
class Hold:
    """Budget set aside for one sequence of calls. See ``CostTracker.hold``."""

    remaining: float


@dataclass
class CostTracker:
    """Counts calls per tier, converts them to the fictional spend, and refuses
    any attempt that would take spend past ``limit``.

    ``held`` is budget promised to sequences already under way. An attempt
    outside a hold can only use what is neither spent nor held.
    """

    calls: dict[str, int] = field(default_factory=lambda: {FAST: 0, SMART: 0})
    failures: int = 0
    limit: float | None = None
    refused: int = 0
    held: float = 0.0
    _cond: threading.Condition = field(default_factory=threading.Condition, repr=False)

    def charge(self, tier: str, hold: Hold | None = None) -> bool:
        """Charge one attempt *before* it is made. False means: don't make it."""
        price = PRICE_PER_CALL[tier]
        with self._cond:
            if hold is not None and hold.remaining + _EPS >= price:
                hold.remaining -= price
                self.held -= price
            elif self.limit is not None and self.spend + self.held + price > self.limit + _EPS:
                self.refused += 1
                return False
            self.calls[tier] += 1
            return True

    def hold(self, amount: float) -> Hold | None:
        """Set ``amount`` aside, or return None if the budget can't cover it.

        If the shortfall is only budget other threads are holding, wait: they
        release what they don't use. None means it would not fit even then.
        """
        with self._cond:
            while self.limit is not None and self.spend + self.held + amount > self.limit + _EPS:
                if self.held <= _EPS:
                    self.refused += 1
                    return None
                self._cond.wait()
            self.held += amount
            return Hold(amount)

    def release(self, hold: Hold) -> None:
        with self._cond:
            self.held -= hold.remaining
            hold.remaining = 0.0
            self._cond.notify_all()

    def record_failure(self) -> None:
        with self._cond:
            self.failures += 1

    @property
    def total_calls(self) -> int:
        return sum(self.calls.values())

    @property
    def spend(self) -> float:
        return sum(PRICE_PER_CALL[tier] * n for tier, n in self.calls.items())

    def summary(self) -> dict:
        return {
            "calls": dict(self.calls),
            "total_calls": self.total_calls,
            "spend_usd": round(self.spend, 4),
            "limit_usd": self.limit,
            "failures": self.failures,
            "refused_by_budget": self.refused,
        }


class MockBackend:
    """Deterministic offline stand-in for the API.

    It exists so the pipeline's plumbing runs without a key. It does not
    understand anything: it hashes the prompt for stable variation, echoes a
    little of the retrieved context, and — if the prompt asks for JSON — emits a
    fixed-shape object that always guesses ``answer``. Expect a score near the
    floor in mock mode; that is not a bug.
    """

    JSON_HINT = re.compile(r"\bjson\b", re.I)
    CONTEXT_HINT = re.compile(
        r"(?:^|\n)(?:#+ |)(?:context|docs?|snippet|source)[^\n]*\n(.+)", re.I | re.S
    )

    def __init__(self) -> None:
        self.latency = float(os.environ.get("MOCK_LATENCY_S", "0"))

    def complete(
        self, tier: str, system: str, prompt: str, max_tokens: int, temperature: float
    ) -> str:
        if self.latency:
            time.sleep(self.latency)
        digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:8]
        excerpt = self._excerpt(prompt)
        if self.JSON_HINT.search(prompt) or self.JSON_HINT.search(system):
            return json.dumps(
                {
                    "action": "answer",
                    "confidence": 0.5,
                    "answer": f"[mock:{digest}] {excerpt}",
                    "summary": f"[mock:{digest}] no real reasoning happened here",
                }
            )
        return (
            f"[mock:{digest}] This is mock output, not a real answer. "
            f"Nearest retrieved text: {excerpt}"
        )

    @staticmethod
    def _excerpt(prompt: str) -> str:
        match = MockBackend.CONTEXT_HINT.search(prompt)
        body = match.group(1) if match else prompt
        flat = " ".join(body.split())
        return flat[:220]


class AnthropicBackend:
    def __init__(self, api_key: str) -> None:
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover - environment problem
            raise LLMError(
                "the `anthropic` package is required for live calls; "
                "pip install -r requirements.txt, or set USE_MOCK=true"
            ) from exc
        self._client = anthropic.Anthropic(api_key=api_key)

    def complete(
        self, tier: str, system: str, prompt: str, max_tokens: int, temperature: float
    ) -> str:
        message = self._client.messages.create(
            model=MODELS[tier],
            max_tokens=max_tokens,
            # SDK 1.x dropped the `temperature` argument. Haiku 4.5 still accepts
            # it in the request body; Sonnet 5 rejects non-default values.
            extra_body={"temperature": temperature} if tier == FAST else None,
            system=system or "You are a helpful assistant.",
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(
            block.text for block in message.content if getattr(block, "type", "") == "text"
        )


class LLMClient:
    """Thread-safe two-tier client.

    ``client.fast(prompt)`` and ``client.smart(prompt)`` are the two levers you
    have. Every call is counted whether or not it succeeds in a useful way, so
    retries cost money exactly like they do in real life.
    """

    def __init__(
        self,
        use_mock: bool | None = None,
        max_retries: int = 3,
        cost: CostTracker | None = None,
        budget: float | None = BUDGET_USD,
    ) -> None:
        api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
        if use_mock is None:
            use_mock = os.environ.get("USE_MOCK", "").lower() in ("1", "true", "yes")
        self.mock = bool(use_mock or not api_key)
        self.backend = MockBackend() if self.mock else AnthropicBackend(api_key)
        self.max_retries = max_retries
        self.cost = cost or CostTracker(limit=budget)

    def complete(
        self,
        prompt: str,
        tier: str = FAST,
        system: str = "",
        max_tokens: int = 1024,
        temperature: float = 0.0,
        hold: Hold | None = None,
    ) -> str:
        if tier not in MODELS:
            raise ValueError(f"unknown tier {tier!r}; expected one of {sorted(MODELS)}")
        last: Exception | None = None
        for attempt in range(self.max_retries):
            # The budget check comes before every attempt, first try or retry.
            if not self.cost.charge(tier, hold):
                raise BudgetExceeded(
                    f"{tier} attempt {attempt + 1} not made: ${self.cost.spend:.3f} spent and "
                    f"${self.cost.held:.3f} held of ${self.cost.limit:.3f}"
                    + (f"; the previous attempt failed: {last}" if last else "")
                )
            try:
                return self.backend.complete(
                    tier, system, prompt, max_tokens, temperature
                )
            except Exception as exc:  # noqa: BLE001 - surfaced below
                last = exc
                self.cost.record_failure()
                if attempt == self.max_retries - 1:
                    break
                time.sleep(2**attempt)
        raise LLMError(f"{tier} call failed after {self.max_retries} attempts: {last}")

    @contextmanager
    def reserve(self, calls: int, tier: str = FAST):
        """Set aside enough for ``calls`` calls at ``tier`` with every retry.

        Use it around a sequence that must finish once begun, so the last step
        can't be refused after the first was paid for. Raises ``BudgetExceeded``
        without spending anything if the budget can't cover the whole sequence.
        """
        amount = PRICE_PER_CALL[tier] * calls * self.max_retries
        hold = self.cost.hold(amount)
        if hold is None:
            raise BudgetExceeded(
                f"could not set aside ${amount:.3f} for {calls} {tier} call(s) with retries: "
                f"${self.cost.spend:.3f} spent of ${self.cost.limit:.3f}"
            )
        try:
            yield hold
        finally:
            self.cost.release(hold)

    def fast(self, prompt: str, **kw) -> str:
        return self.complete(prompt, tier=FAST, **kw)

    def smart(self, prompt: str, **kw) -> str:
        return self.complete(prompt, tier=SMART, **kw)

    def describe(self) -> str:
        if self.mock:
            return "mock backend (deterministic, offline, not intelligent)"
        return f"anthropic: fast={MODELS[FAST]} smart={MODELS[SMART]}"
