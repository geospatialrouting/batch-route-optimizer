"""A deterministic, offline routing client.

This exists so the whole test suite — and `--engine fake` on the CLI, which is
genuinely useful for smoke-testing a pipeline before a server is available — can
run with no network. Travel times are haversine distance inflated by a detour
factor and divided by a profile speed, which is crude but monotonic, symmetric
and reproducible, and therefore lets tests assert exact numbers.

It also records what the matrix layer did to it: how many table calls were made,
how large they were, and the peak concurrency observed. Those counters are how
the chunking and concurrency tests verify behaviour rather than guessing at it.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

from ..geo import haversine_m
from .base import ClientCapabilities, RoutingClient, RoutingError, TableResult

DEFAULT_SPEEDS_MPS = {
    "driving": 13.9,
    "car": 13.9,
    "truck": 11.1,
    "bike": 4.5,
    "bicycle": 4.5,
    "foot": 1.4,
    "walking": 1.4,
}


@dataclass
class CallRecord:
    """One recorded ``table()`` invocation."""

    n_sources: int
    n_targets: int
    profile: str


@dataclass
class FakeClient(RoutingClient):
    """Haversine-based stand-in for a real engine.

    Args:
        detour_factor: multiplier applied to straight-line distance to approximate
            road distance. 1.3 is a reasonable European urban average.
        unreachable: pairs of ``(from_id_or_coord, to_id_or_coord)`` — actually
            coordinate tuples — that should come back as ``None`` so unreachability
            handling can be exercised.
        fail_times: number of leading calls that should raise a retryable error,
            used by the retry tests.
        delay_s: artificial per-call latency, which makes peak-concurrency
            measurement meaningful.
    """

    speed_mps: float | None = None
    detour_factor: float = 1.3
    max_table_coordinates: int = 100
    unreachable: set[tuple[tuple[float, float], tuple[float, float]]] = field(default_factory=set)
    fail_times: int = 0
    fail_status: int = 503
    delay_s: float = 0.0
    duration_hook: Callable[[tuple[float, float], tuple[float, float], float], float] | None = None

    name: str = "fake"
    calls: list[CallRecord] = field(default_factory=list)
    peak_concurrency: int = 0
    _in_flight: int = 0
    _failures_emitted: int = 0
    closed: bool = False

    @property
    def capabilities(self) -> ClientCapabilities:
        return ClientCapabilities(max_table_coordinates=self.max_table_coordinates)

    def _speed(self, profile: str) -> float:
        if self.speed_mps is not None:
            return self.speed_mps
        return DEFAULT_SPEEDS_MPS.get(profile.lower(), 13.9)

    def cell(
        self, a: tuple[float, float], b: tuple[float, float], profile: str
    ) -> tuple[float | None, float | None]:
        """Duration/distance for one ordered pair, or ``(None, None)`` if unreachable."""
        if (a, b) in self.unreachable:
            return (None, None)
        dist = haversine_m(a[0], a[1], b[0], b[1]) * self.detour_factor
        dur = dist / self._speed(profile)
        if self.duration_hook is not None:
            dur = self.duration_hook(a, b, dur)
        return (dur, dist)

    async def table(
        self,
        sources: list[tuple[float, float]],
        targets: list[tuple[float, float]],
        *,
        profile: str,
        want_distances: bool = True,
    ) -> TableResult:
        if not sources or not targets:
            raise ValueError("table() requires at least one source and one target")
        total = len(sources) + len(targets)
        if total > self.max_table_coordinates:
            raise ValueError(
                f"block needs {total} coordinates but the fake engine allows "
                f"{self.max_table_coordinates}"
            )
        if self._failures_emitted < self.fail_times:
            self._failures_emitted += 1
            raise RoutingError(
                "fake engine transient failure", engine=self.name, status=self.fail_status
            )
        self.calls.append(CallRecord(len(sources), len(targets), profile))
        self._in_flight += 1
        self.peak_concurrency = max(self.peak_concurrency, self._in_flight)
        try:
            if self.delay_s:
                await asyncio.sleep(self.delay_s)
            durations: list[list[float | None]] = []
            distances: list[list[float | None]] = []
            for a in sources:
                drow: list[float | None] = []
                mrow: list[float | None] = []
                for b in targets:
                    dur, dist = self.cell(a, b, profile)
                    drow.append(dur)
                    mrow.append(dist)
                durations.append(drow)
                distances.append(mrow)
        finally:
            self._in_flight -= 1
        return TableResult(durations=durations, distances=distances if want_distances else None)

    async def route_geometry(
        self,
        waypoints: list[tuple[float, float]],
        *,
        profile: str,  # noqa: ARG002 - the fake ignores the profile by design
    ) -> list[tuple[float, float]]:
        """Straight segments between waypoints — enough to validate GeoJSON output."""
        return list(waypoints)

    async def aclose(self) -> None:
        self.closed = True

    # -- test helpers -------------------------------------------------------

    def block_sizes(self) -> list[tuple[int, int]]:
        """Shapes of every table call made so far."""
        return [(c.n_sources, c.n_targets) for c in self.calls]

    def mark_unreachable(
        self, pairs: Iterable[tuple[tuple[float, float], tuple[float, float]]]
    ) -> None:
        self.unreachable.update(pairs)
