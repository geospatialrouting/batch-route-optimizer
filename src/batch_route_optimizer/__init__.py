"""Batch routing and VRP solving over a local OSRM or Valhalla instance.

Three layers, deliberately separated:

* :mod:`~batch_route_optimizer.clients` — the HTTP seam. Every engine implements
  one small interface, and ``FakeClient`` implements it offline.
* :mod:`~batch_route_optimizer.matrix` — chunking, bounded concurrency, retries
  and caching, producing a dense :class:`~batch_route_optimizer.matrix.Matrix`.
* :mod:`~batch_route_optimizer.solver` — a pure-Python VRP solver that knows
  nothing about HTTP and takes only a matrix.

That separation is why the test suite needs no network and why the solver can be
exercised on hand-built instances with known optima.
"""

from __future__ import annotations

from .cache import MatrixCache
from .clients import FakeClient, OSRMClient, RoutingClient, ValhallaClient, build_client
from .loaders import LoadError, load_depots, load_problem, load_stops, load_vehicles
from .matrix import Matrix, MatrixBuilder, plan_blocks
from .models import Depot, Problem, SolverOptions, Stop, TimeWindow, Vehicle
from .solver import Route, Solution, Unassigned, UnassignedReason, solve

__version__ = "0.3.0"

__all__ = [
    "Depot",
    "FakeClient",
    "LoadError",
    "Matrix",
    "MatrixBuilder",
    "MatrixCache",
    "OSRMClient",
    "Problem",
    "Route",
    "RoutingClient",
    "Solution",
    "SolverOptions",
    "Stop",
    "TimeWindow",
    "Unassigned",
    "UnassignedReason",
    "ValhallaClient",
    "Vehicle",
    "__version__",
    "build_client",
    "load_depots",
    "load_problem",
    "load_stops",
    "load_vehicles",
    "plan_blocks",
    "solve",
]
