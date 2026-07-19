"""Routes, solutions and the evaluation context that scores them.

Routes are stored as plain lists of stop ids. Everything derived — cost, load,
arrival times, feasibility — is computed on demand from the matrix through
:class:`EvalContext`, so there is exactly one definition of what a route costs and
no chance of a cached field drifting out of sync during local search.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from itertools import pairwise

from ..matrix import INF, Matrix
from ..models import Problem, Stop, TimeWindow, Vehicle
from .feasibility import TimeState, Violation, evaluate_sequence


class UnassignedReason(StrEnum):
    """Why a stop could not be served.

    Most tools report a bare list of dropped stops. The reason is what a planner
    actually acts on: a capacity failure means send another van, a time-window
    failure means renegotiate with the customer, and unreachable almost always
    means a geocoding error or a stop that snapped to the wrong side of a barrier.
    """

    CAPACITY = "capacity"
    TIME_WINDOW = "time_window"
    UNREACHABLE = "unreachable"
    NO_VEHICLE = "no_vehicle"
    MAX_STOPS = "max_stops"


@dataclass(slots=True)
class Unassigned:
    """A stop that stayed out of the solution, with a human-readable explanation."""

    stop_id: str
    reason: UnassignedReason
    detail: str


@dataclass
class Route:
    """An ordered visit sequence for one vehicle between its depots."""

    vehicle_id: str
    start_depot: str
    end_depot: str
    stops: list[str] = field(default_factory=list)

    def copy(self) -> Route:
        return Route(self.vehicle_id, self.start_depot, self.end_depot, list(self.stops))

    @property
    def is_empty(self) -> bool:
        return not self.stops

    def node_sequence(self) -> list[str]:
        """Full node id sequence including both depots."""
        return [self.start_depot, *self.stops, self.end_depot]


@dataclass(slots=True)
class RouteMetrics:
    """Everything the report needs about one route."""

    travel_duration_s: float
    travel_distance_m: float
    service_time_s: float
    waiting_time_s: float
    load: float
    capacity: float
    n_stops: int
    start_time_s: float
    end_time_s: float
    feasible: bool
    violation: Violation
    arrival_times: list[float]

    @property
    def total_duration_s(self) -> float:
        """Wall-clock span of the shift, waiting included."""
        return self.end_time_s - self.start_time_s

    @property
    def utilisation(self) -> float:
        """Load as a fraction of capacity; 0.0 for uncapacitated vehicles."""
        if self.capacity in (0.0, INF) or self.capacity != self.capacity:
            return 0.0
        return self.load / self.capacity


@dataclass
class Solution:
    """A complete assignment of stops to vehicle routes, plus what was left out."""

    routes: list[Route] = field(default_factory=list)
    unassigned: list[Unassigned] = field(default_factory=list)
    objective: str = "duration"
    cost: float = 0.0
    iterations: int = 0
    """Improving candidate moves evaluated during local search."""
    moves_applied: int = 0
    elapsed_s: float = 0.0
    seed: int = 0

    def copy(self) -> Solution:
        return Solution(
            routes=[r.copy() for r in self.routes],
            unassigned=list(self.unassigned),
            objective=self.objective,
            cost=self.cost,
            iterations=self.iterations,
            moves_applied=self.moves_applied,
            elapsed_s=self.elapsed_s,
            seed=self.seed,
        )

    @property
    def used_routes(self) -> list[Route]:
        return [r for r in self.routes if r.stops]

    @property
    def assigned_stop_ids(self) -> list[str]:
        return [s for r in self.routes for s in r.stops]

    def route_for(self, stop_id: str) -> Route | None:
        for r in self.routes:
            if stop_id in r.stops:
                return r
        return None


class EvalContext:
    """Binds a :class:`Problem` to its :class:`Matrix` and scores routes.

    Constructed once per solve. Holds the flat lookup tables (demand, service
    time, window, capacity) that the inner loops read millions of times; going
    through pydantic models there would dominate the runtime.
    """

    def __init__(
        self,
        problem: Problem,
        matrix: Matrix,
        *,
        objective: str = "duration",
    ) -> None:
        self.problem = problem
        self.matrix = matrix
        self.objective = objective
        self.vehicles: list[Vehicle] = problem.expanded_vehicles()
        self.vehicle_by_id = {v.id: v for v in self.vehicles}
        self.stop_by_id: dict[str, Stop] = {s.id: s for s in problem.stops}
        self.depot_by_id = {d.id: d for d in problem.depots}
        known = set(matrix.ids)
        missing = [n for n in [*self.stop_by_id, *self.depot_by_id] if n not in known]
        if missing:
            raise KeyError(
                "matrix is missing nodes required by the problem: " + ", ".join(sorted(missing))
            )
        self._idx = {node_id: matrix.index(node_id) for node_id in matrix.ids}
        self._demand = {s.id: s.demand for s in problem.stops}
        self._service = {s.id: s.service_time for s in problem.stops}
        self._window: dict[str, TimeWindow] = {s.id: s.window for s in problem.stops}
        for d in problem.depots:
            self._demand[d.id] = 0.0
            self._service[d.id] = 0.0
            self._window[d.id] = d.window

    # -- primitive lookups --------------------------------------------------

    def arc(self, a: str, b: str) -> float:
        """Objective cost of the arc ``a -> b``.

        Self-arcs are forced to zero. Engines occasionally report a small non-zero
        cost for a node to itself (snapping jitter), and the local-search delta
        formulas assume ``c(x, x) == 0`` when a route collapses to empty.
        """
        if a == b:
            return 0.0
        return self.matrix.cost(self._idx[a], self._idx[b], self.objective)

    def travel(self, a: str, b: str) -> float:
        return self.matrix.durations[self._idx[a]][self._idx[b]]

    def metres(self, a: str, b: str) -> float:
        return self.matrix.distance(self._idx[a], self._idx[b])

    def demand(self, stop_id: str) -> float:
        return self._demand[stop_id]

    def service(self, node_id: str) -> float:
        return self._service[node_id]

    def window(self, node_id: str) -> TimeWindow:
        return self._window[node_id]

    # -- route scoring ------------------------------------------------------

    def route_cost(self, route: Route) -> float:
        """Sum of arc costs over the full node sequence, ``inf`` if any arc is missing."""
        seq = route.node_sequence()
        if not route.stops:
            return 0.0
        return sum(self.arc(a, b) for a, b in pairwise(seq))

    def sequence_cost(self, nodes: list[str]) -> float:
        return sum(self.arc(a, b) for a, b in pairwise(nodes))

    def route_load(self, route: Route) -> float:
        return sum(self._demand[s] for s in route.stops)

    def timing(self, route: Route) -> TimeState:
        """Forward simulate a route from its vehicle's shift start."""
        vehicle = self.vehicle_by_id[route.vehicle_id]
        seq = route.node_sequence()
        travel = [0.0] + [self.travel(a, b) for a, b in pairwise(seq)]
        service = [self.service(n) for n in seq]
        windows = [self._window[n] for n in seq]
        # The vehicle's shift bounds the depot nodes on both ends.
        windows[0] = _intersect(windows[0], vehicle.shift)
        windows[-1] = _intersect(windows[-1], vehicle.shift)
        return evaluate_sequence(travel, service, windows, start_time=vehicle.shift.start)

    def check(self, route: Route) -> Violation:
        """Full feasibility verdict for a route, most actionable violation first."""
        vehicle = self.vehicle_by_id[route.vehicle_id]
        if vehicle.max_stops is not None and len(route.stops) > vehicle.max_stops:
            return Violation.MAX_STOPS
        if self.route_load(route) > vehicle.capacity + 1e-9:
            return Violation.CAPACITY
        state = self.timing(route)
        if state.feasible:
            return Violation.NONE
        if state.violation is Violation.TIME_WINDOW and state.violation_position in (
            0,
            len(route.stops) + 1,
        ):
            return Violation.SHIFT
        return state.violation

    def is_feasible(self, route: Route) -> bool:
        return self.check(route) is Violation.NONE

    def metrics(self, route: Route) -> RouteMetrics:
        """Full per-route metrics for reporting and export."""
        vehicle = self.vehicle_by_id[route.vehicle_id]
        seq = route.node_sequence()
        state = self.timing(route)
        travel_s = sum(self.travel(a, b) for a, b in pairwise(seq))
        travel_m = sum(self.metres(a, b) for a, b in pairwise(seq))
        return RouteMetrics(
            travel_duration_s=travel_s if route.stops else 0.0,
            travel_distance_m=travel_m if route.stops else 0.0,
            service_time_s=sum(self.service(s) for s in route.stops),
            waiting_time_s=state.total_wait,
            load=self.route_load(route),
            capacity=vehicle.capacity,
            n_stops=len(route.stops),
            start_time_s=state.start[0] if state.start else vehicle.shift.start,
            end_time_s=state.finish_time,
            feasible=self.check(route) is Violation.NONE,
            violation=self.check(route),
            arrival_times=list(state.arrival),
        )

    def solution_cost(self, solution: Solution) -> float:
        return sum(self.route_cost(r) for r in solution.routes)


def _intersect(a: TimeWindow, b: TimeWindow) -> TimeWindow:
    """Tightest window satisfying both; empty intersections collapse to a point.

    Collapsing rather than raising keeps the solver's job simple — an impossible
    depot/shift combination shows up as an ordinary infeasible route and is then
    explained by the unassigned-reason classifier.
    """
    start = max(a.start, b.start)
    end = min(a.end, b.end)
    if end < start:
        return TimeWindow(start=start, end=start)
    return TimeWindow(start=start, end=end)
