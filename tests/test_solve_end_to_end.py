"""Whole-solve behaviour on instances whose optimum is known by construction."""

from __future__ import annotations

import math

import pytest

from batch_route_optimizer.models import Depot, Problem, SolverOptions, Stop, TimeWindow, Vehicle
from batch_route_optimizer.solver import solve
from batch_route_optimizer.solver.engine import try_insert_unassigned
from batch_route_optimizer.solver.solution import (
    EvalContext,
    Route,
    Solution,
    UnassignedReason,
)
from conftest import planar_matrix

# Two clusters far apart; the optimum is one route per cluster.
CLUSTERS = {
    "D": (0.0, 0.0),
    "L1": (-10.0, 1.0),
    "L2": (-10.0, -1.0),
    "L3": (-11.0, 0.0),
    "R1": (10.0, 1.0),
    "R2": (10.0, -1.0),
    "R3": (11.0, 0.0),
}


def cluster_problem(capacity: float = 3.0, count: int = 2) -> Problem:
    return Problem(
        depots=[Depot(id="D", lat=0, lon=0)],
        vehicles=[Vehicle(id="v", capacity=capacity, count=count)],
        stops=[
            Stop(id=name, lat=CLUSTERS[name][1], lon=CLUSTERS[name][0], demand=1.0)
            for name in ("L1", "L2", "L3", "R1", "R2", "R3")
        ],
    )


def test_solver_separates_two_distant_clusters():
    problem = cluster_problem()
    solution, _ = solve(problem, planar_matrix(CLUSTERS), SolverOptions(time_budget_s=2.0))
    assert not solution.unassigned
    assert len(solution.used_routes) == 2
    for route in solution.used_routes:
        prefixes = {s[0] for s in route.stops}
        assert len(prefixes) == 1, f"route mixed clusters: {route.stops}"


def test_solution_is_deterministic_for_a_given_seed():
    problem = cluster_problem()
    matrix = planar_matrix(CLUSTERS)

    def run(seed: int):
        sol, _ = solve(problem, matrix, SolverOptions(seed=seed, time_budget_s=1.0))
        return [(r.vehicle_id, tuple(r.stops)) for r in sol.routes], round(sol.cost, 9)

    assert run(11) == run(11)


def test_every_stop_is_served_exactly_once():
    problem = cluster_problem()
    solution, _ = solve(problem, planar_matrix(CLUSTERS), SolverOptions(time_budget_s=1.0))
    served = solution.assigned_stop_ids
    assert sorted(served) == sorted(s.id for s in problem.stops)
    assert len(served) == len(set(served))


def test_solution_never_exceeds_vehicle_capacity():
    problem = cluster_problem(capacity=2.0, count=4)
    matrix = planar_matrix(CLUSTERS)
    solution, _ = solve(problem, matrix, SolverOptions(time_budget_s=1.0))
    ctx = EvalContext(problem, matrix)
    assert all(ctx.route_load(r) <= 2.0 for r in solution.used_routes)


def test_distance_objective_is_honoured():
    problem = cluster_problem()
    matrix = planar_matrix(CLUSTERS, speed=2.0)  # durations differ from distances
    solution, _ = solve(problem, matrix, SolverOptions(objective="distance", time_budget_s=1.0))
    ctx = EvalContext(problem, matrix, objective="distance")
    assert solution.objective == "distance"
    assert solution.cost == pytest.approx(sum(ctx.route_cost(r) for r in solution.routes))


def test_local_search_improves_on_the_construction_result():
    problem = cluster_problem(capacity=6.0, count=1)
    matrix = planar_matrix(CLUSTERS)
    constructed, _ = solve(
        problem,
        matrix,
        SolverOptions(
            time_budget_s=1.0,
            enable_two_opt=False,
            enable_or_opt=False,
            enable_relocate=False,
            enable_swap=False,
        ),
    )
    improved, _ = solve(problem, matrix, SolverOptions(time_budget_s=2.0))
    assert improved.cost <= constructed.cost + 1e-9


def test_solve_reports_elapsed_and_seed():
    problem = cluster_problem()
    solution, stats = solve(
        problem, planar_matrix(CLUSTERS), SolverOptions(seed=99, time_budget_s=0.5)
    )
    assert solution.seed == 99
    assert solution.elapsed_s >= 0.0
    assert stats.stopped_on in {"converged", "time_budget", "max_iterations"}


# -- unassigned classification --------------------------------------------


def test_stop_heavier_than_every_vehicle_is_a_capacity_failure():
    problem = Problem(
        depots=[Depot(id="D", lat=0, lon=0)],
        vehicles=[Vehicle(id="v", capacity=5.0)],
        stops=[Stop(id="A", lat=0, lon=1, demand=1.0), Stop(id="HEAVY", lat=0, lon=2, demand=50.0)],
    )
    matrix = planar_matrix({"D": (0.0, 0.0), "A": (1.0, 0.0), "HEAVY": (2.0, 0.0)})
    solution, _ = solve(problem, matrix, SolverOptions(time_budget_s=0.5))
    reasons = {u.stop_id: u for u in solution.unassigned}
    assert reasons["HEAVY"].reason is UnassignedReason.CAPACITY
    assert "50" in reasons["HEAVY"].detail


def test_stop_outside_every_shift_is_a_time_window_failure():
    problem = Problem(
        depots=[Depot(id="D", lat=0, lon=0)],
        vehicles=[Vehicle(id="v", capacity=50.0, shift=TimeWindow(start=0.0, end=1000.0))],
        stops=[
            Stop(id="A", lat=0, lon=1),
            Stop(id="LATE", lat=0, lon=2, window=TimeWindow(start=0.0, end=0.5)),
        ],
    )
    matrix = planar_matrix({"D": (0.0, 0.0), "A": (1.0, 0.0), "LATE": (2.0, 0.0)})
    solution, _ = solve(problem, matrix, SolverOptions(time_budget_s=0.5))
    reasons = {u.stop_id: u for u in solution.unassigned}
    assert reasons["LATE"].reason is UnassignedReason.TIME_WINDOW
    assert "earliest any vehicle can arrive" in reasons["LATE"].detail


def test_stop_the_engine_cannot_route_to_is_unreachable():
    problem = Problem(
        depots=[Depot(id="D", lat=0, lon=0)],
        vehicles=[Vehicle(id="v", capacity=50.0)],
        stops=[Stop(id="A", lat=0, lon=1), Stop(id="ISLAND", lat=0, lon=2)],
    )
    matrix = planar_matrix({"D": (0.0, 0.0), "A": (1.0, 0.0), "ISLAND": (2.0, 0.0)})
    i = matrix.index("ISLAND")
    for j in range(matrix.size):
        matrix.durations[i][j] = math.inf
        matrix.durations[j][i] = math.inf
    solution, _ = solve(problem, matrix, SolverOptions(time_budget_s=0.5))
    reasons = {u.stop_id: u for u in solution.unassigned}
    assert reasons["ISLAND"].reason is UnassignedReason.UNREACHABLE
    assert "coordinates" in reasons["ISLAND"].detail


def test_exhausted_fleet_is_a_no_vehicle_failure():
    problem = Problem(
        depots=[Depot(id="D", lat=0, lon=0)],
        vehicles=[Vehicle(id="v", capacity=1.0, count=1)],
        stops=[
            Stop(id="A", lat=0, lon=1, demand=1.0),
            Stop(id="B", lat=0, lon=2, demand=1.0),
        ],
    )
    matrix = planar_matrix({"D": (0.0, 0.0), "A": (1.0, 0.0), "B": (2.0, 0.0)})
    solution, _ = solve(problem, matrix, SolverOptions(time_budget_s=0.5))
    assert len(solution.unassigned) == 1
    assert solution.unassigned[0].reason is UnassignedReason.NO_VEHICLE


def test_capacity_takes_precedence_over_time_window_in_the_diagnosis():
    """A stop that is both too heavy and too late is reported as a capacity problem."""
    problem = Problem(
        depots=[Depot(id="D", lat=0, lon=0)],
        vehicles=[Vehicle(id="v", capacity=5.0, shift=TimeWindow(start=0.0, end=1000.0))],
        stops=[
            Stop(id="A", lat=0, lon=1),
            Stop(
                id="BOTH",
                lat=0,
                lon=2,
                demand=99.0,
                window=TimeWindow(start=0.0, end=0.1),
            ),
        ],
    )
    matrix = planar_matrix({"D": (0.0, 0.0), "A": (1.0, 0.0), "BOTH": (2.0, 0.0)})
    solution, _ = solve(problem, matrix, SolverOptions(time_budget_s=0.5))
    assert solution.unassigned[0].reason is UnassignedReason.CAPACITY


def test_max_stops_exhaustion_is_reported_as_no_vehicle():
    problem = Problem(
        depots=[Depot(id="D", lat=0, lon=0)],
        vehicles=[Vehicle(id="v", capacity=50.0, max_stops=1, count=1)],
        stops=[Stop(id="A", lat=0, lon=1), Stop(id="B", lat=0, lon=2)],
    )
    matrix = planar_matrix({"D": (0.0, 0.0), "A": (1.0, 0.0), "B": (2.0, 0.0)})
    solution, _ = solve(problem, matrix, SolverOptions(time_budget_s=0.5))
    assert len(solution.unassigned) == 1
    assert solution.unassigned[0].reason is UnassignedReason.NO_VEHICLE


def test_reinsertion_recovers_stops_dropped_by_construction():
    problem = cluster_problem(capacity=6.0, count=1)
    matrix = planar_matrix(CLUSTERS)
    ctx = EvalContext(problem, matrix)
    solution = Solution(routes=[Route("v", "D", "D", ["L1"])])
    inserted = try_insert_unassigned(ctx, solution)
    assert inserted == 5
    assert sorted(solution.assigned_stop_ids) == ["L1", "L2", "L3", "R1", "R2", "R3"]


def test_reinsertion_refuses_to_break_feasibility():
    problem = Problem(
        depots=[Depot(id="D", lat=0, lon=0)],
        vehicles=[Vehicle(id="v", capacity=1.0)],
        stops=[
            Stop(id="A", lat=0, lon=1, demand=1.0),
            Stop(id="B", lat=0, lon=2, demand=1.0),
        ],
    )
    matrix = planar_matrix({"D": (0.0, 0.0), "A": (1.0, 0.0), "B": (2.0, 0.0)})
    ctx = EvalContext(problem, matrix)
    solution = Solution(routes=[Route("v", "D", "D", ["A"])])
    assert try_insert_unassigned(ctx, solution) == 0


def test_max_vehicles_is_a_hard_cap_that_reinsertion_cannot_defeat():
    """Re-insertion must not refill routes the vehicle cap removed."""
    problem = cluster_problem(capacity=6.0, count=4)
    solution, _ = solve(
        problem,
        planar_matrix(CLUSTERS),
        SolverOptions(max_vehicles=1, time_budget_s=1.0),
    )
    assert len(solution.used_routes) == 1
