"""Valhalla client (`/sources_to_targets` and `/route`)."""

from __future__ import annotations

import random
from typing import Any

import httpx

from .base import ClientCapabilities, RoutingClient, RoutingError, TableResult
from .retry import RetryPolicy, with_retry

_DEFAULT_TIMEOUT = httpx.Timeout(connect=5.0, read=120.0, write=10.0, pool=5.0)

_PROFILE_TO_COSTING = {
    "driving": "auto",
    "car": "auto",
    "auto": "auto",
    "truck": "truck",
    "bike": "bicycle",
    "bicycle": "bicycle",
    "foot": "pedestrian",
    "walking": "pedestrian",
    "pedestrian": "pedestrian",
}


def _decode_polyline6(encoded: str) -> list[tuple[float, float]]:
    """Decode Valhalla's precision-6 encoded polyline into ``(lat, lon)`` pairs.

    Valhalla uses 1e-6 precision rather than Google's 1e-5; decoding inline avoids
    a dependency for what is twenty lines of integer arithmetic.
    """
    coords: list[tuple[float, float]] = []
    index = 0
    lat = 0
    lon = 0
    length = len(encoded)
    while index < length:
        for is_lon in (False, True):
            shift = 0
            result = 0
            while index < length:
                byte = ord(encoded[index]) - 63
                index += 1
                result |= (byte & 0x1F) << shift
                shift += 5
                if byte < 0x20:
                    break
            delta = ~(result >> 1) if result & 1 else (result >> 1)
            if is_lon:
                lon += delta
            else:
                lat += delta
        coords.append((lat / 1e6, lon / 1e6))
    return coords


class ValhallaClient(RoutingClient):
    """Talks to a Valhalla HTTP server.

    Valhalla's matrix limits are set per-costing in ``valhalla.json``
    (``max_matrix_locations``, commonly 50). Distances come back in the units
    requested; we always ask for kilometres and convert to metres so the rest of
    the codebase deals in one unit.
    """

    name = "valhalla"

    def __init__(
        self,
        base_url: str = "http://localhost:8002",
        *,
        max_table_coordinates: int = 50,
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

    @staticmethod
    def costing_for(profile: str) -> str:
        """Map a generic profile name onto a Valhalla costing model."""
        try:
            return _PROFILE_TO_COSTING[profile.lower()]
        except KeyError:
            raise ValueError(
                f"unsupported profile {profile!r} for Valhalla; known profiles: "
                + ", ".join(sorted(_PROFILE_TO_COSTING))
            ) from None

    async def _post_json(self, path: str, body: dict[str, Any]) -> dict:
        async def once() -> dict:
            resp = await self._client.post(f"{self.base_url}{path}", json=body)
            resp.raise_for_status()
            return resp.json()

        payload = await with_retry(once, policy=self._retry, engine=self.name, rng=self._rng)
        if "error" in payload:
            raise RoutingError(
                f"Valhalla error {payload.get('error_code')}: {payload['error']}",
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
                f"block of {len(sources)}x{len(targets)} needs {total} locations but this "
                f"Valhalla server allows {self._caps.max_table_coordinates}"
            )
        body = {
            "sources": [{"lat": lat, "lon": lon} for lat, lon in sources],
            "targets": [{"lat": lat, "lon": lon} for lat, lon in targets],
            "costing": self.costing_for(profile),
            "units": "km",
        }
        payload = await self._post_json("/sources_to_targets", body)
        rows = payload.get("sources_to_targets")
        if rows is None:
            raise RoutingError("Valhalla response contained no matrix", engine=self.name)
        durations: list[list[float | None]] = [[None] * len(targets) for _ in sources]
        distances: list[list[float | None]] = [[None] * len(targets) for _ in sources]
        for i, row in enumerate(rows):
            for j, cell in enumerate(row):
                if cell is None:
                    continue
                si = cell.get("from_index", i)
                ti = cell.get("to_index", j)
                durations[si][ti] = cell.get("time")
                km = cell.get("distance")
                distances[si][ti] = None if km is None else km * 1000.0
        return TableResult(durations=durations, distances=distances if want_distances else None)

    async def route_geometry(
        self, waypoints: list[tuple[float, float]], *, profile: str
    ) -> list[tuple[float, float]]:
        if len(waypoints) < 2:
            return list(waypoints)
        body = {
            "locations": [{"lat": lat, "lon": lon} for lat, lon in waypoints],
            "costing": self.costing_for(profile),
            "directions_options": {"units": "km"},
        }
        payload = await self._post_json("/route", body)
        legs = payload.get("trip", {}).get("legs") or []
        if not legs:
            raise RoutingError(
                "Valhalla returned no legs for the requested route", engine=self.name
            )
        coords: list[tuple[float, float]] = []
        for leg in legs:
            shape = leg.get("shape")
            if not shape:
                continue
            decoded = _decode_polyline6(shape)
            if coords and decoded and coords[-1] == decoded[0]:
                decoded = decoded[1:]
            coords.extend(decoded)
        return coords
