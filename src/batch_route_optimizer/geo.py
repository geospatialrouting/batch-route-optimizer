"""Geodesic helpers.

Deliberately hand-rolled rather than pulled from a geospatial binary package:
the only geometry this tool needs is great-circle distance and a bounding box,
and depending on GDAL/geopandas would make the project painful to install on
the three Python versions we support.
"""

from __future__ import annotations

import math

EARTH_RADIUS_M = 6_371_008.8
"""Mean Earth radius (IUGG) in metres."""


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in metres between two WGS84 points.

    Used by :class:`~batch_route_optimizer.clients.fake.FakeClient` so tests get a
    deterministic, metric-consistent matrix without a routing server, and by the
    matrix loader to sanity-check that engine distances are not wildly implausible.
    """
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = phi2 - phi1
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * EARTH_RADIUS_M * math.asin(math.sqrt(min(1.0, a)))


def bounding_box(
    points: list[tuple[float, float]],
) -> tuple[float, float, float, float]:
    """Return ``(min_lat, min_lon, max_lat, max_lon)`` for a list of ``(lat, lon)``.

    Raises:
        ValueError: if ``points`` is empty, because an empty bbox has no meaningful
            value and silently returning zeros would hide loader bugs.
    """
    if not points:
        raise ValueError("bounding_box() requires at least one point")
    lats = [p[0] for p in points]
    lons = [p[1] for p in points]
    return (min(lats), min(lons), max(lats), max(lons))
