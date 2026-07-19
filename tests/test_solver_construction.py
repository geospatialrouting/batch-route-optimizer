"""Savings construction and capacity/time-window feasibility during merging."""

from __future__ import annotations

import math

import pytest

from batch_route_optimizer.models import Depot, Problem, SolverOptions, Stop, TimeWindow, Vehicle
from batch_route_optimizer.solver.savings import (
    assign_stops_to_depots,
    build_initial_solution,
    compute_savings,
)
from batch_route_optimizer.solver.solution import EvalContext, Route
from conftest import planar_matrix, simple_problem

LINE = {"D": (0.0, 0.0), "P1": (1.0, 0.0), "P2": (2.0, 0.0), "P3": (3.0, 0.0)}


def line_problem(**vehicle_kwargs) -> tuple[Problem, EvalContext]:
    problem = Problem(
        depots=[Depot(id="D", lat=0, lon=0)],
        vehicles=[Vehicle(id="v", **({"capacity": 100.0} | vehicle_kwargs))],
        stops=[
            Stop(id="P1", lat=0, lon=1, demand=1),
            Stop(id="P2", lat=0, lon=2, demand=1),
            Stop(id="P3", lat=0, lon=3, demand=1),
        ],
    )
    return problem, EvalContext(problem, planar_matrix(LINE))


def test_savings_are_positive_and_sorted_descending():
    _, ctx = line_problem()
    savings = compute_savings(ctx, "D", ["P1", "P2", "P3"])
    assert savings
    assert all(s.value > 0 for s in savings)
    assert [s.value for s in savings] == sorted((s.value for s in savings), reverse=True)


def test_savings_formula_matches_clarke_wright_by_hand():
    _, ctx = line_problem()
    savings = {(s.a, s.b): s.value for s in compute_savings(ctx, "D", ["P1", "P2", "P3"])}
    # s(P1,P2) = c(P1,D) + c(D,P2) - c(P1,P2) = 1 + 2 - 1 = 2
    assert savings[("P1", "P2")] == pytest.approx(2.0)
    # s(P1,P3) = 1 + 3 - 2 = 2
    assert savings[("P1", "P3")] == pytest.approx(2.0)


def test_savings_lambda_penalises_long_hops():
    _, ctx = line_problem()
    plain = {(s.a, s.b): s.value for s in compute_savings(ctx, "D", ["P1", "P3"], 1.0)}
    shaped = {(s.a, s.b): s.value for s in compute_savings(ctx, "D", ["P1", "P3"], 1.5)}
    assert shaped[("P1", "P3")] < plain[("P1", "P3")]
    # At lambda = 2 the saving becomes non-positive and the merge is dropped entirely.
    assert not compute_savings(ctx, "D", ["P1", "P3"], 2.0)


def test_savings_skip_unreachable_arcs():
    problem, _ = line_problem()
    matrix = planar_matrix(LINE)
    matrix.durations[matrix.index("P1")][matrix.index("P2")] = math.inf
    ctx = EvalContext(problem, matrix)
    pairs = {(s.a, s.b) for s in compute_savings(ctx, "D", ["P1", "P2", "P3"])}
    assert ("P1", "P2") not in pairs
    assert ("P2", "P1") in pairs


def test_construction_finds_the_known_optimum_on_a_line():
    problem, ctx = line_problem()
    solution = build_initial_solution(ctx, SolverOptions())
    routes = solution.used_routes
    assert len(routes) == 1
    assert routes[0].stops in (["P1", "P2", "P3"], ["P3", "P2", "P1"])
    # Optimal out-and-back cost on the line is 2 * 3 = 6.
    assert ctx.route_cost(routes[0]) == pytest.approx(6.0)


def test_construction_respects_capacity_and_splits_routes():
    problem = Problem(
        depots=[Depot(id="D", lat=0, lon=0)],
        vehicles=[Vehicle(id="v", capacity=2.0, count=3)],
        stops=[
            Stop(id="P1", lat=0, lon=1, demand=1),
            Stop(id="P2", lat=0, lon=2, demand=1),
            Stop(id="P3", lat=0, lon=3, demand=1),
        ],
    )
    ctx = EvalContext(problem, planar_matrix(LINE))
    solution = build_initial_solution(ctx, SolverOptions())
    assert len(solution.used_routes) == 2
    assert all(ctx.route_load(r) <= 2.0 for r in solution.used_routes)
    assert sorted(solution.assigned_stop_ids) == ["P1", "P2", "P3"]


def test_construction_respects_max_stops():
    problem = Problem(
        depots=[Depot(id="D", lat=0, lon=0)],
        vehicles=[Vehicle(id="v", capacity=100.0, max_stops=1, count=3)],
        stops=[
            Stop(id="P1", lat=0, lon=1),
            Stop(id="P2", lat=0, lon=2),
            Stop(id="P3", lat=0, lon=3),
        ],
    )
    ctx = EvalContext(problem, planar_matrix(LINE))
    solution = build_initial_solution(ctx, SolverOptions())
    assert all(len(r.stops) <= 1 for r in solution.routes)


def test_construction_respects_time_windows():
    """P3 must be served before P1 opens, so the merged P1->P2->P3 order is illegal."""
    problem = Problem(
        depots=[Depot(id="D", lat=0, lon=0)],
        vehicles=[Vehicle(id="v", capacity=100.0, count=3)],
        stops=[
            Stop(id="P1", lat=0, lon=1, window=TimeWindow(start=100.0, end=200.0)),
            Stop(id="P2", lat=0, lon=2, window=TimeWindow(start=100.0, end=200.0)),
            Stop(id="P3", lat=0, lon=3, window=TimeWindow(start=0.0, end=3.5)),
        ],
    )
    ctx = EvalContext(problem, planar_matrix(LINE))
    solution = build_initial_solution(ctx, SolverOptions())
    for route in solution.used_routes:
        assert ctx.is_feasible(route)
    assert sorted(solution.assigned_stop_ids) == ["P1", "P2", "P3"]


def test_tight_window_makes_a_stop_unservable_during_construction():
    problem = Problem(
        depots=[Depot(id="D", lat=0, lon=0)],
        vehicles=[Vehicle(id="v", capacity=100.0)],
        stops=[
            Stop(id="P1", lat=0, lon=1),
            Stop(id="P3", lat=0, lon=3, window=TimeWindow(start=0.0, end=1.0)),
        ],
    )
    ctx = EvalContext(problem, planar_matrix(LINE))
    solution = build_initial_solution(ctx, SolverOptions())
    assert "P3" not in solution.assigned_stop_ids


def test_nearest_depot_assignment_splits_territories():
    points = {"D1": (0.0, 0.0), "D2": (100.0, 0.0), "A": (1.0, 0.0), "B": (99.0, 0.0)}
    problem = Problem(
        depots=[Depot(id="D1", lat=0, lon=0), Depot(id="D2", lat=0, lon=100)],
        vehicles=[
            Vehicle(id="v1", capacity=10.0, start_depot="D1"),
            Vehicle(id="v2", capacity=10.0, start_depot="D2"),
        ],
        stops=[Stop(id="A", lat=0, lon=1), Stop(id="B", lat=0, lon=99)],
    )
    ctx = EvalContext(problem, planar_matrix(points))
    groups = assign_stops_to_depots(ctx, ["A", "B"])
    assert groups["D1"] == ["A"]
    assert groups["D2"] == ["B"]


def test_stops_unreachable_from_every_depot_are_not_grouped():
    points = {"D": (0.0, 0.0), "A": (1.0, 0.0), "B": (2.0, 0.0)}
    problem = simple_problem(
        stops=[Stop(id="A", lat=0, lon=1), Stop(id="B", lat=0, lon=2)],
    )
    matrix = planar_matrix(points)
    matrix.durations[matrix.index("D")][matrix.index("B")] = math.inf
    matrix.durations[matrix.index("B")][matrix.index("D")] = math.inf
    ctx = EvalContext(problem, matrix)
    groups = assign_stops_to_depots(ctx, ["A", "B"])
    assert groups["D"] == ["A"]


def test_max_vehicles_caps_the_number_of_used_routes():
    problem = Problem(
        depots=[Depot(id="D", lat=0, lon=0)],
        vehicles=[Vehicle(id="v", capacity=1.0, count=3)],
        stops=[
            Stop(id="P1", lat=0, lon=1, demand=1),
            Stop(id="P2", lat=0, lon=2, demand=1),
            Stop(id="P3", lat=0, lon=3, demand=1),
        ],
    )
    ctx = EvalContext(problem, planar_matrix(LINE))
    solution = build_initial_solution(ctx, SolverOptions(max_vehicles=2))
    assert len(solution.used_routes) <= 2
    # Surplus routes must be discarded, not emptied, or re-insertion would refill them.
    assert len(solution.routes) <= 2


def test_eval_context_rejects_a_matrix_missing_problem_nodes():
    problem, _ = line_problem()
    partial = planar_matrix({"D": (0.0, 0.0), "P1": (1.0, 0.0)})
    with pytest.raises(KeyError, match="missing nodes"):
        EvalContext(problem, partial)


def test_route_cost_of_an_empty_route_is_zero():
    _, ctx = line_problem()
    assert ctx.route_cost(Route("v", "D", "D", [])) == 0.0


def test_metrics_report_load_capacity_and_utilisation():
    problem = Problem(
        depots=[Depot(id="D", lat=0, lon=0)],
        vehicles=[Vehicle(id="v", capacity=4.0)],
        stops=[Stop(id="P1", lat=0, lon=1, demand=1), Stop(id="P2", lat=0, lon=2, demand=2)],
    )
    ctx = EvalContext(problem, planar_matrix(LINE))
    m = ctx.metrics(Route("v", "D", "D", ["P1", "P2"]))
    assert m.load == 3.0
    assert m.capacity == 4.0
    assert m.utilisation == pytest.approx(0.75)
    assert m.n_stops == 2
    assert m.feasible
