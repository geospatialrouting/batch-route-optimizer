"""Local-search operators: each must never worsen the objective, ever."""

from __future__ import annotations

import pytest

from batch_route_optimizer.models import Depot, Problem, SolverOptions, Stop, TimeWindow, Vehicle
from batch_route_optimizer.solver.localsearch import (
    improve,
    or_opt_moves,
    relocate_moves,
    swap_moves,
    two_opt_moves,
)
from batch_route_optimizer.solver.solution import EvalContext, Route, Solution
from conftest import planar_matrix

# A unit square: depot at a corner, four stops on the square's corners.
SQUARE = {
    "D": (0.0, 0.0),
    "A": (0.0, 1.0),
    "B": (1.0, 1.0),
    "C": (1.0, 0.0),
}


def square_ctx(*, capacity: float = 100.0, windows: dict[str, TimeWindow] | None = None):
    windows = windows or {}
    problem = Problem(
        depots=[Depot(id="D", lat=0, lon=0)],
        vehicles=[Vehicle(id="v1", capacity=capacity), Vehicle(id="v2", capacity=capacity)],
        stops=[
            Stop(
                id=sid,
                lat=SQUARE[sid][1],
                lon=SQUARE[sid][0],
                demand=1.0,
                **({"window": windows[sid]} if sid in windows else {}),
            )
            for sid in ("A", "B", "C")
        ],
    )
    return EvalContext(problem, planar_matrix(SQUARE))


def one_route(stops: list[str], vehicle: str = "v1") -> Solution:
    return Solution(routes=[Route(vehicle, "D", "D", list(stops))])


def two_routes(a: list[str], b: list[str]) -> Solution:
    return Solution(routes=[Route("v1", "D", "D", list(a)), Route("v2", "D", "D", list(b))])


# -- 2-opt -----------------------------------------------------------------


def test_two_opt_finds_the_crossing_and_uncrosses_it():
    ctx = square_ctx()
    solution = one_route(["B", "A", "C"])  # D->B->A->C->D crosses itself
    before = ctx.solution_cost(solution)
    moves = list(two_opt_moves(ctx, solution, 0))
    assert moves, "expected at least one improving reversal"
    best = min(moves, key=lambda m: m.delta)
    solution.routes[0].stops = list(best.new_routes[0])
    assert ctx.solution_cost(solution) < before


def test_two_opt_moves_are_never_worsening():
    ctx = square_ctx()
    for order in (["A", "B", "C"], ["B", "A", "C"], ["C", "A", "B"], ["A", "C", "B"]):
        solution = one_route(order)
        before = ctx.solution_cost(solution)
        for move in two_opt_moves(ctx, solution, 0):
            assert move.delta < 0
            candidate = one_route(list(move.new_routes[0]))
            assert ctx.solution_cost(candidate) == pytest.approx(before + move.delta)


def test_two_opt_yields_nothing_on_short_routes():
    ctx = square_ctx()
    assert list(two_opt_moves(ctx, one_route(["A", "B"]), 0)) == []
    assert list(two_opt_moves(ctx, one_route([]), 0)) == []


def test_two_opt_respects_time_windows():
    """A reversal that would make C late must not be offered."""
    ctx = square_ctx(
        windows={"C": TimeWindow(start=0.0, end=1.5), "A": TimeWindow(start=0.0, end=100.0)}
    )
    solution = one_route(["B", "A", "C"])
    for move in two_opt_moves(ctx, solution, 0):
        candidate = Route("v1", "D", "D", list(move.new_routes[0]))
        assert ctx.is_feasible(candidate)


# -- Or-opt ----------------------------------------------------------------


def test_or_opt_moves_are_never_worsening():
    ctx = square_ctx()
    for order in (["B", "A", "C"], ["A", "C", "B"], ["C", "B", "A"]):
        solution = one_route(order)
        before = ctx.solution_cost(solution)
        for move in or_opt_moves(ctx, solution, 0):
            assert move.delta < 0
            candidate = one_route(list(move.new_routes[0]))
            assert ctx.solution_cost(candidate) == pytest.approx(before + move.delta)


def test_or_opt_preserves_the_stop_set():
    ctx = square_ctx()
    solution = one_route(["B", "A", "C"])
    for move in or_opt_moves(ctx, solution, 0):
        assert sorted(move.new_routes[0]) == ["A", "B", "C"]


def test_or_opt_yields_nothing_on_short_routes():
    ctx = square_ctx()
    assert list(or_opt_moves(ctx, one_route(["A", "B"]), 0)) == []


# -- relocate --------------------------------------------------------------


def test_relocate_moves_are_never_worsening():
    ctx = square_ctx()
    solution = two_routes(["A", "B", "C"], [])
    before = ctx.solution_cost(solution)
    for move in relocate_moves(ctx, solution, 0, 1):
        assert move.delta < 0
        candidate = two_routes(list(move.new_routes[0]), list(move.new_routes[1]))
        assert ctx.solution_cost(candidate) == pytest.approx(before + move.delta)


def test_relocate_preserves_every_stop():
    ctx = square_ctx()
    solution = two_routes(["A", "B"], ["C"])
    for move in relocate_moves(ctx, solution, 0, 1):
        assert sorted(move.new_routes[0] + move.new_routes[1]) == ["A", "B", "C"]


def test_relocate_respects_the_receiving_vehicle_capacity():
    ctx = square_ctx(capacity=1.0)
    solution = two_routes(["A"], ["B"])
    for move in relocate_moves(ctx, solution, 0, 1):
        assert ctx.route_load(Route("v2", "D", "D", list(move.new_routes[1]))) <= 1.0


def test_relocate_is_a_no_op_within_one_route():
    ctx = square_ctx()
    assert list(relocate_moves(ctx, one_route(["A", "B"]), 0, 0)) == []


def test_relocate_from_an_empty_route_yields_nothing():
    ctx = square_ctx()
    assert list(relocate_moves(ctx, two_routes([], ["A"]), 0, 1)) == []


# -- swap ------------------------------------------------------------------


def test_swap_moves_are_never_worsening():
    ctx = square_ctx()
    solution = two_routes(["B", "C"], ["A"])
    before = ctx.solution_cost(solution)
    for move in swap_moves(ctx, solution, 0, 1):
        assert move.delta < 0
        candidate = two_routes(list(move.new_routes[0]), list(move.new_routes[1]))
        assert ctx.solution_cost(candidate) == pytest.approx(before + move.delta)


def test_swap_preserves_route_lengths_and_the_stop_set():
    ctx = square_ctx()
    solution = two_routes(["B", "C"], ["A"])
    for move in swap_moves(ctx, solution, 0, 1):
        assert len(move.new_routes[0]) == 2
        assert len(move.new_routes[1]) == 1
        assert sorted(move.new_routes[0] + move.new_routes[1]) == ["A", "B", "C"]


def test_swap_needs_two_non_empty_routes():
    ctx = square_ctx()
    assert list(swap_moves(ctx, two_routes(["A"], []), 0, 1)) == []
    assert list(swap_moves(ctx, two_routes(["A"], ["B"]), 1, 0)) == []


# -- driver ----------------------------------------------------------------


def test_improve_never_increases_the_objective():
    ctx = square_ctx()
    solution = one_route(["B", "A", "C"])
    solution.cost = ctx.solution_cost(solution)
    before = solution.cost
    improve(ctx, solution, SolverOptions(time_budget_s=1.0))
    assert solution.cost <= before + 1e-9
    assert sorted(solution.assigned_stop_ids) == ["A", "B", "C"]


def test_improve_is_deterministic_for_a_fixed_seed():
    def run(seed: int) -> list[list[str]]:
        ctx = square_ctx()
        solution = two_routes(["B", "A"], ["C"])
        improve(ctx, solution, SolverOptions(seed=seed, time_budget_s=1.0))
        return [r.stops for r in solution.routes]

    assert run(7) == run(7)


def test_improve_stops_on_the_time_budget():
    ctx = square_ctx()
    solution = one_route(["B", "A", "C"])
    ticks = iter([0.0, 100.0, 200.0])
    stats = improve(ctx, solution, SolverOptions(time_budget_s=1.0), clock=lambda: next(ticks))
    assert stats.stopped_on == "time_budget"


def test_improve_stops_on_the_iteration_cap():
    ctx = square_ctx()
    solution = one_route(["B", "A", "C"])
    stats = improve(ctx, solution, SolverOptions(max_iterations=1, time_budget_s=10.0))
    assert stats.stopped_on == "max_iterations"


def test_first_improvement_strategy_also_converges():
    ctx = square_ctx()
    solution = one_route(["B", "A", "C"])
    solution.cost = ctx.solution_cost(solution)
    before = solution.cost
    improve(ctx, solution, SolverOptions(strategy="first", time_budget_s=1.0))
    assert solution.cost <= before


def test_disabling_every_operator_leaves_the_solution_untouched():
    ctx = square_ctx()
    solution = one_route(["B", "A", "C"])
    improve(
        ctx,
        solution,
        SolverOptions(
            enable_two_opt=False,
            enable_or_opt=False,
            enable_relocate=False,
            enable_swap=False,
        ),
    )
    assert solution.routes[0].stops == ["B", "A", "C"]


def test_search_stats_attribute_accepted_moves_to_operators():
    ctx = square_ctx()
    solution = one_route(["B", "A", "C"])
    stats = improve(ctx, solution, SolverOptions(time_budget_s=1.0))
    assert stats.accepted >= 1
    assert sum(stats.by_operator.values()) == stats.accepted
