"""OSRM client (`/table` and `/route` services)."""

from __future__ import annotations

import random

import httpx

from .base import ClientCapabilities, RoutingClient, RoutingError, TableResult
from .retry import RetryPolicy, with_retry

_DEFAULT_TIMEOUT = httpx.Timeout(connect=5.0, read=60.0, write=10.0, pool=5.0)


def _coord_string(coords: list[tuple[float, float]]) -> str:
    """OSRM wants ``lon,lat`` pairs; this is the single place that flip happens."""
    return ";".join(f"{lon:.6f},{lat:.6f}" for lat, lon in coords)


class OSRMClient(RoutingClient):
    """Talks to an OSRM HTTP server.

    A stock ``osrm-routed`` build caps ``/table`` at 100 coordinates
    (``--max-table-size``); the default here matches that so the matrix builder
    chunks correctly out of the box. Raise ``max_table_coordinates`` if you run a
    server configured with a larger limit — it is the single biggest lever on
    throughput for large matrices.
    """

    name = "osrm"

    def __init__(
        self,
        base_url: str = "http://localhost:5000",
        *,
        max_table_coordinates: int = 100,
        client: httpx.AsyncClient | None = None,
        retry: RetryPolicy | None = None,
        timeout: httpx.Timeout | float = _DEFAULT_TIMEOUT,
        seed: int = 0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._caps = ClientCapabilities(max_table_coordinates=max_table_coordinates)
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=timeout)
        self._retry = retry or RetryPolicy()
        self._rng = random.Random(seed)

    @property
    def capabilities(self) -> ClientCapabilities:
        return self._caps

    async def aclose(self) -> None:
        if self._owns_client and not self._client.is_closed:
            await self._client.aclose()

    async def _get_json(self, url: str, params: dict[str, str]) -> dict:
        async def once() -> dict:
            resp = await self._client.get(url, params=params)
            resp.raise_for_status()
            return resp.json()

        payload = await with_retry(once, policy=self._retry, engine=self.name, rng=self._rng)
        if payload.get("code") not in (None, "Ok"):
            raise RoutingError(
                f"OSRM returned code={payload.get('code')!r}: {payload.get('message', '')}",
                engine=self.name,
            )
        return payload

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
        if total > self._caps.max_table_coordinates:
            raise ValueError(
                f"block of {len(sources)}x{len(targets)} needs {total} coordinates but this "
                f"OSRM server allows {self._caps.max_table_coordinates}; let MatrixBuilder "
                "chunk the request instead of calling table() directly"
            )
        coords = sources + targets
        params = {
            "sources": ";".join(str(i) for i in range(len(sources))),
            "destinations": ";".join(str(i + len(sources)) for i in range(len(targets))),
            "annotations": "duration,distance" if want_distances else "duration",
        }
        url = f"{self.base_url}/table/v1/{profile}/{_coord_string(coords)}"
        payload = await self._get_json(url, params)
        durations = payload.get("durations")
        if durations is None:
            raise RoutingError("OSRM response contained no durations", engine=self.name)
        distances = payload.get("distances") if want_distances else None
        return TableResult(durations=durations, distances=distances)

    async def route_geometry(
        self, waypoints: list[tuple[float, float]], *, profile: str
    ) -> list[tuple[float, float]]:
        if len(waypoints) < 2:
            return list(waypoints)
        url = f"{self.base_url}/route/v1/{profile}/{_coord_string(waypoints)}"
        payload = await self._get_json(
            url, {"overview": "full", "geometries": "geojson", "steps": "false"}
        )
        routes = payload.get("routes") or []
        if not routes:
            raise RoutingError(
                "OSRM returned no route for the requested waypoints", engine=self.name
            )
        coords = routes[0]["geometry"]["coordinates"]
        return [(lat, lon) for lon, lat in coords]
