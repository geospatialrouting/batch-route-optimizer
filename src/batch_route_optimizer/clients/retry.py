"""Retry policy shared by the HTTP-backed clients.

Self-hosted OSRM and Valhalla fail in bursts: a container restart, a cold mmap,
an nginx 502 while a new build swaps in. Retrying 5xx and timeouts with
exponential backoff plus *jitter* (so a hundred concurrent matrix blocks do not
re-collide in lockstep) turns those bursts into a slow request instead of a
failed run. 4xx is never retried — a malformed coordinate will stay malformed.
"""

from __future__ import annotations

import asyncio
import random
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TypeVar

import httpx

from .base import RoutingError

T = TypeVar("T")

RETRYABLE_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})


@dataclass(slots=True, frozen=True)
class RetryPolicy:
    """Exponential backoff with full jitter.

    ``attempts`` counts the *total* number of tries, so ``attempts=1`` disables
    retrying entirely, which is what tests that assert on failure paths want.
    """

    attempts: int = 4
    base_delay_s: float = 0.25
    max_delay_s: float = 8.0
    multiplier: float = 2.0
    jitter: bool = True

    def delay_for(self, attempt: int, rng: random.Random) -> float:
        """Delay before retry number ``attempt`` (1-based)."""
        raw = min(self.max_delay_s, self.base_delay_s * (self.multiplier ** (attempt - 1)))
        return rng.uniform(0.0, raw) if self.jitter else raw


def is_retryable(exc: BaseException) -> bool:
    """True for transport failures and 5xx-ish statuses, false for client errors."""
    if isinstance(exc, httpx.TimeoutException | httpx.NetworkError | httpx.RemoteProtocolError):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in RETRYABLE_STATUS
    return isinstance(exc, RoutingError) and exc.status in RETRYABLE_STATUS


async def with_retry(
    fn: Callable[[], Awaitable[T]],
    *,
    policy: RetryPolicy,
    engine: str,
    rng: random.Random | None = None,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> T:
    """Call ``fn`` until it succeeds or the policy is exhausted.

    ``sleep`` is injectable so tests exercise the full backoff ladder instantly
    instead of actually waiting several seconds.
    """
    rng = rng or random.Random(0)
    last: BaseException | None = None
    for attempt in range(1, policy.attempts + 1):
        try:
            return await fn()
        except Exception as exc:  # noqa: BLE001 - re-raised below once exhausted
            if not is_retryable(exc) or attempt == policy.attempts:
                if isinstance(exc, RoutingError):
                    raise
                raise RoutingError(
                    f"{engine} request failed after {attempt} attempt(s): {exc}",
                    engine=engine,
                    status=getattr(getattr(exc, "response", None), "status_code", None),
                ) from exc
            last = exc
            await sleep(policy.delay_for(attempt, rng))
    raise RoutingError(  # pragma: no cover - loop always returns or raises
        f"{engine} request failed: {last}", engine=engine
    )
