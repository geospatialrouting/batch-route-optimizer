"""Clarke–Wright savings construction (parallel variant).

Starting from one out-and-back route per stop, the savings of merging the route
ending at ``i`` with the route starting at ``j`` is

    s(i, j) = c(depot, j) + c(i, depot) - lambda * c(i, j)

Merges are considered in descending savings order and applied whenever the result
stays capacity-, time-window- and shift-feasible. The *parallel* variant keeps all
routes alive simultaneously rather than growing one at a time, which reliably
produces better starting solutions and — importantly for this tool — degrades
gracefully when constraints block most merges.

``lambda`` (``SolverOptions.savings_lambda``) is the route-shape parameter from
Yellow's generalised savings: values above 1 penalise long inter-stop hops and
produce rounder, more circumferential routes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..models import SolverOptions, Vehicle
from .feasibility import Violation
from .solution import EvalContext, Route, Solution


@dataclass(frozen=True, slots=True)
class Saving:
    """One candidate merge, ordered by value then by id for determinism."""

    value: float
    a: str
    b: str

    def sort_key(self) -> tuple[float, str, str]:
        return (-self.value, self.a, self.b)


def compute_savings(
    ctx: EvalContext, depot: str, stop_ids: list[str], lambda_: float = 1.0
) -> list[Saving]:
    """All positive savings for merging pairs of stops served from ``depot``.

    Pairs whose connecting arc is unreachable are skipped outright — merging
    across a missing arc can never produce a feasible route, and keeping them in
    the list only slows the sort down.
    """
    savings: list[Saving] = []
    for i, a in enumerate(stop_ids):
        for b in stop_ids[i + 1 :]:
            for x, y in ((a, b), (b, a)):
                arc = ctx.arc(x, y)
                back = ctx.arc(x, depot)
                out = ctx.arc(depot, y)
                if not (math.isfinite(arc) and math.isfinite(back) and math.isfinite(out)):
                    continue
                value = back + out - lambda_ * arc
                if value > 0:
                    savings.append(Saving(value, x, y))
    savings.sort(key=Saving.sort_key)
    return savings


def assign_stops_to_depots(ctx: EvalContext, stop_ids: list[str]) -> dict[str, list[str]]:
    """Group stops by their cheapest reachable depot.

    Multi-depot VRP is decomposed this way rather than solved jointly: nearest-depot
    assignment is near-optimal whenever depot territories are geographically
    separated (which is why you have multiple depots), and it keeps the savings
    computation quadratic in the *territory* size instead of the whole problem.
    """
    groups: dict[str, list[str]] = {d.id: [] for d in ctx.problem.depots}
    depot_ids = [d.id for d in ctx.problem.depots]
    for stop in stop_ids:
        best: str | None = None
        best_cost = math.inf
        for depot in depot_ids:
            cost = ctx.arc(depot, stop) + ctx.arc(stop, depot)
            if cost < best_cost:
                best, best_cost = depot, cost
        if best is None or not math.isfinite(best_cost):
            # Unreachable from every depot; leave it for the classifier to explain.
            continue
        groups[best].append(stop)
    return groups


def _vehicles_by_depot(ctx: EvalContext) -> dict[str, list[Vehicle]]:
    by_depot: dict[str, list[Vehicle]] = {d.id: [] for d in ctx.problem.depots}
    for v in ctx.vehicles:
        by_depot.setdefault(v.start_depot or ctx.problem.depots[0].id, []).append(v)
    for vehicles in by_depot.values():
        vehicles.sort(key=lambda v: (-v.capacity, v.id))
    return by_depot


def build_initial_solution(ctx: EvalContext, options: SolverOptions) -> Solution:
    """Construct a feasible starting solution with parallel savings.

    Stops that cannot be merged into any vehicle's route are simply left out; the
    reason classifier in :mod:`~batch_route_optimizer.solver.reasons` decides
    afterwards *why*, using the full problem rather than the merge history — the
    merge history tends to blame whichever constraint happened to be checked
    first, which is misleading.
    """
    groups = assign_stops_to_depots(ctx, [s.id for s in ctx.problem.stops])
    vehicles_by_depot = _vehicles_by_depot(ctx)
    routes: list[Route] = []

    for depot, stop_ids in groups.items():
        if not stop_ids:
            continue
        fleet = vehicles_by_depot.get(depot, [])
        if not fleet:
            continue
        template = fleet[0]
        singles: dict[str, Route] = {}
        for stop in stop_ids:
            candidate = Route(template.id, depot, template.end_depot or depot, [stop])
            if ctx.check(candidate) is Violation.NONE:
                singles[stop] = candidate

        head: dict[str, str] = {s: s for s in singles}  # stop -> route key it starts
        tail: dict[str, str] = {s: s for s in singles}  # stop -> route key it ends
        members: dict[str, Route] = dict(singles)

        for saving in compute_savings(ctx, depot, list(singles), options.savings_lambda):
            key_a = tail.get(saving.a)
            key_b = head.get(saving.b)
            if key_a is None or key_b is None or key_a == key_b:
                continue
            route_a, route_b = members[key_a], members[key_b]
            if route_a.stops[-1] != saving.a or route_b.stops[0] != saving.b:
                continue
            merged = Route(
                template.id, depot, template.end_depot or depot, route_a.stops + route_b.stops
            )
            if ctx.check(merged) is not Violation.NONE:
                continue
            members[key_a] = merged
            del members[key_b]
            tail.pop(route_a.stops[-1], None)
            head.pop(route_b.stops[0], None)
            head[merged.stops[0]] = key_a
            tail[merged.stops[-1]] = key_a

        ordered = sorted(members.values(), key=lambda r: (-ctx.route_load(r), r.stops[0]))
        for route, vehicle in zip(ordered, fleet, strict=False):
            bound = Route(vehicle.id, depot, vehicle.end_depot or depot, list(route.stops))
            if ctx.check(bound) is Violation.NONE:
                routes.append(bound)
            else:
                # A route feasible for the template vehicle may exceed a smaller one;
                # keep whatever prefix fits rather than dropping the whole route.
                routes.append(_largest_feasible_prefix(ctx, bound))
        # Vehicles with no route still exist and can receive stops in local search.
        for vehicle in fleet[len(ordered) :]:
            routes.append(Route(vehicle.id, depot, vehicle.end_depot or depot, []))

    if options.max_vehicles is not None:
        routes = _cap_vehicle_count(ctx, routes, options.max_vehicles)

    solution = Solution(routes=routes, objective=options.objective, seed=options.seed)
    solution.cost = ctx.solution_cost(solution)
    return solution


def _largest_feasible_prefix(ctx: EvalContext, route: Route) -> Route:
    """Trim from the end until the route becomes feasible."""
    trimmed = route.copy()
    while trimmed.stops and ctx.check(trimmed) is not Violation.NONE:
        trimmed.stops.pop()
    return trimmed


def _cap_vehicle_count(ctx: EvalContext, routes: list[Route], max_vehicles: int) -> list[Route]:
    """Keep at most ``max_vehicles`` routes, preferring the most heavily loaded.

    Surplus routes are *discarded*, not emptied. Emptying them would leave the
    later re-insertion pass free to refill them, silently defeating the cap — which
    is exactly the bug this shape of code usually has.
    """
    used = [r for r in routes if r.stops]
    idle = [r for r in routes if not r.stops]
    used.sort(key=lambda r: (-ctx.route_load(r), -len(r.stops), r.vehicle_id))
    kept = used[:max_vehicles]
    return kept + idle[: max(0, max_vehicles - len(kept))]
