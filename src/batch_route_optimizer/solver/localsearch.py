"""Local-search improvement operators.

Four neighbourhoods, all constrained-feasible and all *strictly* improving:

* **2-opt** — reverse a segment within one route.
* **Or-opt** — relocate a segment of 1–3 stops within one route, either orientation.
* **relocate** — move one stop from one route into another.
* **swap** — exchange one stop between two routes.

Every candidate's cost delta is evaluated in O(1) from arc costs; the expensive
capacity/time-window check only runs on candidates that actually improve. That
ordering is what keeps a few hundred stops interactive.

Because only strict improvements are accepted, the objective is monotonically
non-increasing across the whole search — a property the test suite asserts
directly for each operator.
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass

from ..models import SolverOptions
from .feasibility import Violation
from .solution import EvalContext, Route, Solution

EPS = 1e-7
"""Improvements below this are ignored, so float noise cannot cause infinite loops."""


@dataclass(slots=True)
class Move:
    """A candidate change: its cost delta and the routes it would produce."""

    delta: float
    route_indices: tuple[int, ...]
    new_routes: tuple[list[str], ...]
    operator: str


@dataclass(slots=True)
class SearchStats:
    """What the improvement phase actually did — surfaced in the solve report."""

    iterations: int = 0
    accepted: int = 0
    by_operator: dict[str, int] | None = None
    stopped_on: str = "converged"

    def record(self, operator: str) -> None:
        if self.by_operator is None:
            self.by_operator = {}
        self.by_operator[operator] = self.by_operator.get(operator, 0) + 1


def _apply(solution: Solution, move: Move) -> None:
    for idx, stops in zip(move.route_indices, move.new_routes, strict=True):
        solution.routes[idx].stops = list(stops)


def _feasible(ctx: EvalContext, route: Route, stops: list[str]) -> bool:
    candidate = Route(route.vehicle_id, route.start_depot, route.end_depot, stops)
    return ctx.check(candidate) is Violation.NONE


# -- intra-route operators -------------------------------------------------


def two_opt_moves(ctx: EvalContext, solution: Solution, r: int) -> Iterator[Move]:
    """Yield improving segment reversals for route ``r``.

    Deltas account for the *internal* cost of the reversed segment, not just the
    two cut arcs. On a symmetric matrix those internal costs cancel, but OSRM and
    Valhalla matrices are asymmetric (one-way streets, turn restrictions) and
    ignoring the difference silently accepts worsening moves.
    """
    route = solution.routes[r]
    seq = route.node_sequence()
    n = len(route.stops)
    if n < 3:
        return
    prefix = [0.0] * (len(seq))
    for k in range(1, len(seq)):
        prefix[k] = prefix[k - 1] + ctx.arc(seq[k - 1], seq[k])
    for i in range(1, n + 1):
        reversed_cost = 0.0
        for j in range(i + 1, n + 1):
            reversed_cost += ctx.arc(seq[j], seq[j - 1])
            before = (
                ctx.arc(seq[i - 1], seq[i]) + (prefix[j] - prefix[i]) + ctx.arc(seq[j], seq[j + 1])
            )
            after = ctx.arc(seq[i - 1], seq[j]) + reversed_cost + ctx.arc(seq[i], seq[j + 1])
            delta = after - before
            if delta >= -EPS:
                continue
            stops = route.stops[: i - 1] + route.stops[i - 1 : j][::-1] + route.stops[j:]
            if _feasible(ctx, route, stops):
                yield Move(delta, (r,), (stops,), "two_opt")


def or_opt_moves(
    ctx: EvalContext, solution: Solution, r: int, max_segment: int = 3
) -> Iterator[Move]:
    """Yield improving intra-route segment relocations (Or-opt), both orientations."""
    route = solution.routes[r]
    stops = route.stops
    n = len(stops)
    if n < 3:
        return
    base = ctx.sequence_cost([route.start_depot, *stops, route.end_depot])
    for length in range(1, min(max_segment, n - 1) + 1):
        for i in range(0, n - length + 1):
            segment = stops[i : i + length]
            orientations = [segment] if length == 1 else [segment, segment[::-1]]
            remainder = stops[:i] + stops[i + length :]
            for p in range(len(remainder) + 1):
                if p == i:
                    continue
                for oriented in orientations:
                    candidate = remainder[:p] + list(oriented) + remainder[p:]
                    delta = (
                        ctx.sequence_cost([route.start_depot, *candidate, route.end_depot]) - base
                    )
                    if delta >= -EPS:
                        continue
                    if _feasible(ctx, route, candidate):
                        yield Move(delta, (r,), (candidate,), "or_opt")


# -- inter-route operators -------------------------------------------------


def relocate_moves(ctx: EvalContext, solution: Solution, a: int, b: int) -> Iterator[Move]:
    """Yield improving moves of a single stop out of route ``a`` into route ``b``."""
    if a == b:
        return
    ra, rb = solution.routes[a], solution.routes[b]
    if not ra.stops:
        return
    seq_a = ra.node_sequence()
    seq_b = rb.node_sequence()
    for i, stop in enumerate(ra.stops):
        gain = (
            ctx.arc(seq_a[i], stop) + ctx.arc(stop, seq_a[i + 2]) - ctx.arc(seq_a[i], seq_a[i + 2])
        )
        new_a = ra.stops[:i] + ra.stops[i + 1 :]
        for p in range(len(rb.stops) + 1):
            add = (
                ctx.arc(seq_b[p], stop)
                + ctx.arc(stop, seq_b[p + 1])
                - ctx.arc(seq_b[p], seq_b[p + 1])
            )
            delta = add - gain
            if delta >= -EPS:
                continue
            new_b = rb.stops[:p] + [stop] + rb.stops[p:]
            if _feasible(ctx, ra, new_a) and _feasible(ctx, rb, new_b):
                yield Move(delta, (a, b), (new_a, new_b), "relocate")


def swap_moves(ctx: EvalContext, solution: Solution, a: int, b: int) -> Iterator[Move]:
    """Yield improving exchanges of one stop between routes ``a`` and ``b``."""
    if a >= b:
        return
    ra, rb = solution.routes[a], solution.routes[b]
    if not ra.stops or not rb.stops:
        return
    seq_a = ra.node_sequence()
    seq_b = rb.node_sequence()
    for i, sa in enumerate(ra.stops):
        for j, sb in enumerate(rb.stops):
            before = (
                ctx.arc(seq_a[i], sa)
                + ctx.arc(sa, seq_a[i + 2])
                + ctx.arc(seq_b[j], sb)
                + ctx.arc(sb, seq_b[j + 2])
            )
            after = (
                ctx.arc(seq_a[i], sb)
                + ctx.arc(sb, seq_a[i + 2])
                + ctx.arc(seq_b[j], sa)
                + ctx.arc(sa, seq_b[j + 2])
            )
            delta = after - before
            if delta >= -EPS:
                continue
            new_a = ra.stops[:i] + [sb] + ra.stops[i + 1 :]
            new_b = rb.stops[:j] + [sa] + rb.stops[j + 1 :]
            if _feasible(ctx, ra, new_a) and _feasible(ctx, rb, new_b):
                yield Move(delta, (a, b), (new_a, new_b), "swap")


# -- driver ----------------------------------------------------------------


def iter_moves(
    ctx: EvalContext, solution: Solution, options: SolverOptions, rng: random.Random
) -> Iterator[Move]:
    """Enumerate the enabled neighbourhoods in a shuffled but seeded order.

    Shuffling matters for first-improvement search: a fixed scan order biases the
    search towards low-numbered routes and gets stuck in the same local optimum
    every time. Seeding the shuffle keeps runs reproducible.
    """
    n = len(solution.routes)
    order = list(range(n))
    rng.shuffle(order)
    for r in order:
        if options.enable_two_opt:
            yield from two_opt_moves(ctx, solution, r)
        if options.enable_or_opt:
            yield from or_opt_moves(ctx, solution, r)
    pairs = [(a, b) for a in order for b in order if a != b]
    rng.shuffle(pairs)
    for a, b in pairs:
        if options.enable_relocate:
            yield from relocate_moves(ctx, solution, a, b)
        if options.enable_swap:
            yield from swap_moves(ctx, solution, min(a, b), max(a, b))


def improve(
    ctx: EvalContext,
    solution: Solution,
    options: SolverOptions,
    *,
    clock: Callable[[], float] = time.monotonic,
) -> SearchStats:
    """Run local search until convergence, the time budget, or the iteration cap.

    ``clock`` is injectable so tests can drive the budget deterministically instead
    of sleeping.
    """
    rng = random.Random(options.seed)
    stats = SearchStats(by_operator={})
    deadline = clock() + options.time_budget_s
    improving = True
    while improving:
        if stats.iterations >= options.max_iterations:
            stats.stopped_on = "max_iterations"
            break
        if clock() >= deadline:
            stats.stopped_on = "time_budget"
            break
        improving = False
        best: Move | None = None
        for move in iter_moves(ctx, solution, options, rng):
            stats.iterations += 1
            if options.strategy == "first":
                best = move
                break
            if best is None or move.delta < best.delta:
                best = move
            if stats.iterations >= options.max_iterations:
                break
        if best is not None and best.delta < -EPS:
            _apply(solution, best)
            solution.cost += best.delta
            stats.accepted += 1
            stats.record(best.operator)
            improving = True
    solution.iterations = stats.iterations
    solution.moves_applied += stats.accepted
    solution.cost = ctx.solution_cost(solution)
    return stats
