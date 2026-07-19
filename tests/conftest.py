"""Shared fixtures and hand-built instances.

Nothing here touches the network. Matrices are built either from planar points
(so optimal tours can be reasoned about by hand) or from the deterministic
``FakeClient``.
"""

from __future__ import annotations

import math

import pytest

from batch_route_optimizer.matrix import Matrix
from batch_route_optimizer.models import Depot, Problem, Stop, TimeWindow, Vehicle


def planar_matrix(points: dict[str, tuple[float, float]], *, speed: float = 1.0) -> Matrix:
    """Symmetric Euclidean matrix over planar points, so optima are checkable by hand.

    ``lat``/``lon`` are set from the planar coordinates too; they are never used
    for the arithmetic, only so that exports have something to emit.
    """
    ids = list(points)
    durations = [[math.dist(points[a], points[b]) / speed for b in ids] for a in ids]
    distances = [[math.dist(points[a], points[b]) for b in ids] for a in ids]
    coords = [(points[i][1], points[i][0]) for i in ids]
    return Matrix(ids=ids, coords=coords, durations=durations, distances=distances)


@pytest.fixture
def square_points() -> dict[str, tuple[float, float]]:
    """Depot at the origin with four stops on a unit square around it."""
    return {
        "D": (0.0, 0.0),
        "A": (1.0, 1.0),
        "B": (-1.0, 1.0),
        "C": (-1.0, -1.0),
        "E": (1.0, -1.0),
    }


@pytest.fixture
def square_matrix(square_points: dict[str, tuple[float, float]]) -> Matrix:
    return planar_matrix(square_points)


def simple_problem(
    *,
    stops: list[Stop] | None = None,
    vehicles: list[Vehicle] | None = None,
    depots: list[Depot] | None = None,
) -> Problem:
    depots = depots or [Depot(id="D", lat=0.0, lon=0.0)]
    stops = stops or [
        Stop(id="A", lat=1.0, lon=1.0),
        Stop(id="B", lat=1.0, lon=-1.0),
        Stop(id="C", lat=-1.0, lon=-1.0),
        Stop(id="E", lat=-1.0, lon=1.0),
    ]
    vehicles = vehicles or [Vehicle(id="v1", capacity=100.0, start_depot=depots[0].id)]
    return Problem(depots=depots, vehicles=vehicles, stops=stops)


@pytest.fixture
def square_problem(square_points) -> Problem:
    return simple_problem()


def window(start: str | float, end: str | float) -> TimeWindow:
    """Convenience constructor accepting seconds."""
    return TimeWindow(start=float(start), end=float(end))


@pytest.fixture
def line_points() -> dict[str, tuple[float, float]]:
    """Depot plus four collinear stops — the optimal tour order is obvious."""
    return {
        "D": (0.0, 0.0),
        "P1": (1.0, 0.0),
        "P2": (2.0, 0.0),
        "P3": (3.0, 0.0),
        "P4": (4.0, 0.0),
    }
