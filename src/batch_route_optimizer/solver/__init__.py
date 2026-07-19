"""Pure-Python VRP solver: savings construction plus constrained local search.

Nothing in this package imports httpx or knows a routing engine exists. It takes a
:class:`~batch_route_optimizer.matrix.Matrix` and returns a
:class:`~batch_route_optimizer.solver.solution.Solution`, which is what makes it
testable against hand-built instances with known optimal answers.
"""

from __future__ import annotations

from .engine import evaluate, solve, try_insert_unassigned
from .feasibility import (
    TimeState,
    Violation,
    concat_feasible,
    evaluate_sequence,
    latest_feasible_start,
)
from .localsearch import (
    SearchStats,
    improve,
    or_opt_moves,
    relocate_moves,
    swap_moves,
    two_opt_moves,
)
from .reasons import classify, explain_unassigned
from .savings import assign_stops_to_depots, build_initial_solution, compute_savings
from .solution import (
    EvalContext,
    Route,
    RouteMetrics,
    Solution,
    Unassigned,
    UnassignedReason,
)

__all__ = [
    "EvalContext",
    "Route",
    "RouteMetrics",
    "SearchStats",
    "Solution",
    "TimeState",
    "Unassigned",
    "UnassignedReason",
    "Violation",
    "assign_stops_to_depots",
    "build_initial_solution",
    "classify",
    "compute_savings",
    "concat_feasible",
    "evaluate",
    "evaluate_sequence",
    "explain_unassigned",
    "improve",
    "latest_feasible_start",
    "or_opt_moves",
    "relocate_moves",
    "solve",
    "swap_moves",
    "try_insert_unassigned",
    "two_opt_moves",
]
