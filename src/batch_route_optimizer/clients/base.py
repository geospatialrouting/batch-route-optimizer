"""The transport seam.

Every routing engine is reached through :class:`RoutingClient`. Keeping this
interface narrow — one table call, one geometry call — is what lets the entire
test suite run against :class:`~batch_route_optimizer.clients.fake.FakeClient`
with no network at all, and what makes adding a new engine a ~80 line file.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field


@dataclass(slots=True)
class TableResult:
    """Durations (seconds) and optional distances (metres) for one source×target block.

    Missing entries are ``None`` rather than ``inf`` so that "the engine could not
    route this pair" stays distinguishable from "this pair is very far away" —
    the difference decides whether an unassigned stop is reported as *unreachable*
    or merely *out of range*.
    """

    durations: list[list[float | None]]
    distances: list[list[float | None]] | None = None

    @property
    def shape(self) -> tuple[int, int]:
        rows = len(self.durations)
        cols = len(self.durations[0]) if rows else 0
        return (rows, cols)


class RoutingError(RuntimeError):
    """Raised when a routing engine cannot serve a request.

    Carries the engine name and, where available, the HTTP status so the CLI can
    tell the user whether to fix their server, their coordinates or their flags.
    """

    def __init__(self, message: str, *, engine: str, status: int | None = None) -> None:
        super().__init__(message)
        self.engine = engine
        self.status = status


@dataclass(slots=True)
class ClientCapabilities:
    """What a given engine deployment will accept.

    ``max_table_coordinates`` is the total number of coordinates allowed in one
    table request (sources + targets for OSRM). The matrix builder derives its
    block size from this, so getting it right is the difference between a fast
    run and a wall of HTTP 400s.
    """

    max_table_coordinates: int = 100
    supports_distances: bool = True
    supports_geometry: bool = True
    extra: dict[str, str] = field(default_factory=dict)


class RoutingClient(abc.ABC):
    """Abstract async routing engine client."""

    name: str = "abstract"

    @property
    @abc.abstractmethod
    def capabilities(self) -> ClientCapabilities:
        """Limits and features of this engine deployment."""

    @abc.abstractmethod
    async def table(
        self,
        sources: list[tuple[float, float]],
        targets: list[tuple[float, float]],
        *,
        profile: str,
        want_distances: bool = True,
    ) -> TableResult:
        """Return the duration/distance table for ``sources`` × ``targets``.

        Coordinates are ``(lat, lon)``; engines that speak lon/lat convert
        internally so callers never have to think about ordering.
        """

    @abc.abstractmethod
    async def route_geometry(
        self, waypoints: list[tuple[float, float]], *, profile: str
    ) -> list[tuple[float, float]]:
        """Return the road-following polyline through ``waypoints`` as ``(lat, lon)``.

        Only called when the user asks for real geometry in the GeoJSON export; a
        straight-line fallback keeps the export usable when the engine cannot
        produce a route.
        """

    async def aclose(self) -> None:  # noqa: B027 - optional hook, not every client owns a transport
        """Release transport resources. Safe to call more than once."""

    async def __aenter__(self) -> RoutingClient:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()
