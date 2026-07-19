"""Explaining why a stop could not be served.

A dropped stop with no explanation forces the planner to re-run the solve by hand
with one constraint relaxed at a time. This module does that bisection once,
cheaply, and in a fixed precedence order:

1. **unreachable** — the engine cannot route between this stop and any depot.
   Nearly always a bad coordinate or a stop that snapped behind a barrier, and it
   makes every other diagnosis meaningless, so it is checked first.
2. **capacity** — the stop's demand exceeds every vehicle that could serve it.
3. **time_window** — the stop cannot be served even as the only stop on a route.
4. **max_stops** — a per-vehicle stop cap left no room.
5. **no_vehicle** — nothing intrinsic is wrong; the fleet simply ran out.

Precedence matters: a stop that is both too heavy and outside every shift should
be reported as a capacity problem, because that is the constraint you would have
to fix first.
"""

from __future__ import annotations

import math

from .feasibility import Violation
from .solution import EvalContext, Route, Solution, Unassigned, UnassignedReason


def _seconds(value: float) -> str:
    """Format seconds as ``H:MM:SS`` for messages a planner can read at a glance."""
    if not math.isfinite(value):
        return "unbounded"
    total = int(round(value))
    return f"{total // 3600:d}:{(total % 3600) // 60:02d}:{total % 60:02d}"


def classify(ctx: EvalContext, stop_id: str) -> Unassigned:
    """Diagnose a single unassigned stop against the full problem."""
    stop = ctx.stop_by_id[stop_id]
    depots = ctx.problem.depots

    reachable = [
        d.id
        for d in depots
        if math.isfinite(ctx.travel(d.id, stop_id)) and math.isfinite(ctx.travel(stop_id, d.id))
    ]
    if not reachable:
        return Unassigned(
            stop_id,
            UnassignedReason.UNREACHABLE,
            f"no depot can reach {stop_id} and return; check the coordinates "
            f"({stop.lat:.5f}, {stop.lon:.5f}) and that they fall inside the routing graph",
        )

    candidates = [v for v in ctx.vehicles if (v.start_depot or depots[0].id) in reachable]
    if not candidates:
        return Unassigned(
            stop_id,
            UnassignedReason.NO_VEHICLE,
            f"{stop_id} is only reachable from depot(s) {', '.join(reachable)}, "
            "which have no vehicles assigned",
        )

    max_capacity = max(v.capacity for v in candidates)
    if stop.demand > max_capacity + 1e-9:
        return Unassigned(
            stop_id,
            UnassignedReason.CAPACITY,
            f"demand {stop.demand:g} exceeds the largest available vehicle capacity "
            f"{max_capacity:g}",
        )

    if all(v.max_stops is not None and v.max_stops < 1 for v in candidates):
        return Unassigned(
            stop_id, UnassignedReason.MAX_STOPS, "every candidate vehicle allows zero stops"
        )

    # Can any vehicle serve this stop alone? If not, the window (or the shift) is
    # the binding constraint rather than competition from other stops.
    solo_violations: set[Violation] = set()
    for vehicle in candidates:
        depot = vehicle.start_depot or depots[0].id
        route = Route(vehicle.id, depot, vehicle.end_depot or depot, [stop_id])
        verdict = ctx.check(route)
        if verdict is Violation.NONE:
            return Unassigned(
                stop_id,
                UnassignedReason.NO_VEHICLE,
                f"{stop_id} is servable on its own but no vehicle had spare capacity or "
                "time once the rest of the fleet was loaded",
            )
        solo_violations.add(verdict)

    if Violation.TIME_WINDOW in solo_violations or Violation.SHIFT in solo_violations:
        arrivals = []
        for vehicle in candidates:
            depot = vehicle.start_depot or depots[0].id
            arrivals.append(max(vehicle.shift.start, 0.0) + ctx.travel(depot, stop_id))
        earliest = min(arrivals) if arrivals else float("nan")
        return Unassigned(
            stop_id,
            UnassignedReason.TIME_WINDOW,
            f"window [{_seconds(stop.window.start)}, {_seconds(stop.window.end)}] cannot be "
            f"met: the earliest any vehicle can arrive is {_seconds(earliest)}",
        )
    if Violation.CAPACITY in solo_violations:
        return Unassigned(
            stop_id,
            UnassignedReason.CAPACITY,
            f"demand {stop.demand:g} does not fit any vehicle serving its depot",
        )
    if Violation.MAX_STOPS in solo_violations:
        return Unassigned(
            stop_id, UnassignedReason.MAX_STOPS, "vehicle stop limits left no room for this stop"
        )
    return Unassigned(
        stop_id,
        UnassignedReason.UNREACHABLE,
        f"{stop_id} could not be inserted into any feasible route "
        f"({', '.join(sorted(v.value for v in solo_violations))})",
    )


def explain_unassigned(ctx: EvalContext, solution: Solution) -> list[Unassigned]:
    """Classify every stop absent from ``solution``, in input order."""
    served = set(solution.assigned_stop_ids)
    return [classify(ctx, s.id) for s in ctx.problem.stops if s.id not in served]
