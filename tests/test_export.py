from __future__ import annotations

import csv
import io
import json
import math

import pytest

from batch_route_optimizer.export import (
    matrix_to_csv,
    matrix_to_dict,
    matrix_to_json,
    route_geometries,
    solution_to_csv,
    solution_to_dict,
    solution_to_geojson,
    solution_to_json,
    solution_to_rows,
)
from batch_route_optimizer.matrix import Matrix
from batch_route_optimizer.models import Depot, Problem, SolverOptions, Stop, Vehicle
from batch_route_optimizer.report import plain_summary, render, summary_table, unassigned_table
from batch_route_optimizer.solver import solve
from batch_route_optimizer.solver.solution import (
    EvalContext,
    Solution,
    Unassigned,
    UnassignedReason,
)
from conftest import planar_matrix

POINTS = {"D": (0.0, 0.0), "A": (1.0, 0.0), "B": (2.0, 0.0), "C": (1.0, 1.0)}


@pytest.fixture
def solved():
    problem = Problem(
        depots=[Depot(id="D", lat=0, lon=0)],
        vehicles=[Vehicle(id="v", capacity=10.0)],
        stops=[
            Stop(id="A", lat=0.0, lon=1.0, demand=2.0, service_time=30.0),
            Stop(id="B", lat=0.0, lon=2.0, demand=3.0, service_time=30.0),
            Stop(id="C", lat=1.0, lon=1.0, demand=1.0),
        ],
    )
    matrix = planar_matrix(POINTS)
    solution, _ = solve(problem, matrix, SolverOptions(time_budget_s=0.5))
    return EvalContext(problem, matrix), solution


# -- CSV -------------------------------------------------------------------


def test_solution_csv_has_a_row_per_node_including_depots(solved):
    ctx, solution = solved
    rows = list(csv.DictReader(io.StringIO(solution_to_csv(ctx, solution))))
    assert len(rows) == 5  # depot + 3 stops + depot
    assert rows[0]["node_type"] == "depot"
    assert rows[-1]["node_type"] == "depot"
    assert {r["node_id"] for r in rows if r["node_type"] == "stop"} == {"A", "B", "C"}


def test_solution_csv_cumulative_load_is_monotonic(solved):
    ctx, solution = solved
    rows = solution_to_rows(ctx, solution)
    loads = [r["cumulative_load"] for r in rows]
    assert loads == sorted(loads)
    assert loads[-1] == 6.0


def test_solution_csv_first_leg_has_no_travel(solved):
    ctx, solution = solved
    rows = solution_to_rows(ctx, solution)
    assert rows[0]["leg_duration_s"] == 0.0
    assert rows[1]["leg_duration_s"] > 0.0


def test_solution_csv_arrival_times_are_non_decreasing(solved):
    ctx, solution = solved
    arrivals = [r["arrival_s"] for r in solution_to_rows(ctx, solution)]
    assert arrivals == sorted(arrivals)


# -- JSON ------------------------------------------------------------------


def test_solution_json_is_valid_and_carries_metrics(solved):
    ctx, solution = solved
    payload = json.loads(solution_to_json(ctx, solution))
    assert payload["summary"]["stops_served"] == 3
    assert payload["routes"][0]["n_stops"] == 3
    assert payload["routes"][0]["utilisation"] == pytest.approx(0.6)
    assert len(payload["routes"][0]["arrivals"]) == 5


def test_solution_json_includes_unassigned_reasons(solved):
    ctx, solution = solved
    solution.unassigned = [Unassigned("Z", UnassignedReason.CAPACITY, "too heavy")]
    payload = solution_to_dict(ctx, solution)
    assert payload["unassigned"] == [{"stop_id": "Z", "reason": "capacity", "detail": "too heavy"}]


def test_solution_json_reports_no_capacity_for_uncapacitated_vehicles():
    problem = Problem(
        depots=[Depot(id="D", lat=0, lon=0)],
        vehicles=[Vehicle(id="v")],
        stops=[Stop(id="A", lat=0.0, lon=1.0)],
    )
    matrix = planar_matrix({"D": (0.0, 0.0), "A": (1.0, 0.0)})
    solution, _ = solve(problem, matrix, SolverOptions(time_budget_s=0.2))
    payload = solution_to_dict(EvalContext(problem, matrix), solution)
    assert payload["routes"][0]["capacity"] is None
    assert payload["routes"][0]["utilisation"] == 0.0


# -- GeoJSON ---------------------------------------------------------------


def test_geojson_has_one_linestring_per_route(solved):
    ctx, solution = solved
    fc = solution_to_geojson(ctx, solution)
    lines = [f for f in fc["features"] if f["geometry"]["type"] == "LineString"]
    assert len(lines) == 1
    assert lines[0]["properties"]["n_stops"] == 3


def test_geojson_coordinates_are_lon_lat(solved):
    ctx, solution = solved
    fc = solution_to_geojson(ctx, solution)
    line = next(f for f in fc["features"] if f["geometry"]["type"] == "LineString")
    lon, lat = line["geometry"]["coordinates"][0]
    assert (lat, lon) == (0.0, 0.0)


def test_geojson_marks_unassigned_stops_with_their_reason(solved):
    ctx, solution = solved
    solution.routes[0].stops = ["A", "B"]
    solution.unassigned = [Unassigned("C", UnassignedReason.TIME_WINDOW, "too late")]
    fc = solution_to_geojson(ctx, solution)
    dropped = [
        f
        for f in fc["features"]
        if f["properties"].get("stop_id") == "C" and not f["properties"].get("assigned")
    ]
    assert len(dropped) == 1
    assert dropped[0]["properties"]["reason"] == "time_window"


def test_geojson_can_omit_point_features(solved):
    ctx, solution = solved
    fc = solution_to_geojson(ctx, solution, include_stops=False)
    assert all(f["geometry"]["type"] == "LineString" for f in fc["features"])


def test_geojson_uses_supplied_route_geometry(solved):
    ctx, solution = solved
    geoms = {solution.used_routes[0].vehicle_id: [(1.0, 2.0), (3.0, 4.0)]}
    fc = solution_to_geojson(ctx, solution, geometries=geoms)
    line = next(f for f in fc["features"] if f["geometry"]["type"] == "LineString")
    assert line["geometry"]["coordinates"] == [[2.0, 1.0], [4.0, 3.0]]


async def test_route_geometries_fall_back_to_waypoints_on_engine_failure(solved):
    ctx, solution = solved

    class Broken:
        async def route_geometry(self, waypoints, *, profile):
            raise RuntimeError("engine down")

    geoms = await route_geometries(ctx, solution, Broken())
    assert len(geoms[solution.used_routes[0].vehicle_id]) == 5


async def test_route_geometries_without_a_client_uses_straight_legs(solved):
    ctx, solution = solved
    geoms = await route_geometries(ctx, solution, None)
    assert geoms[solution.used_routes[0].vehicle_id][0] == (0.0, 0.0)


# -- matrix exports --------------------------------------------------------


def test_matrix_wide_csv_is_square():
    m = planar_matrix(POINTS)
    rows = list(csv.reader(io.StringIO(matrix_to_csv(m))))
    assert rows[0] == ["from_id", "D", "A", "B", "C"]
    assert len(rows) == 5


def test_matrix_long_csv_has_one_row_per_ordered_pair():
    m = planar_matrix(POINTS)
    rows = list(csv.DictReader(io.StringIO(matrix_to_csv(m, long_format=True))))
    assert len(rows) == 16
    assert rows[0]["from_id"] == "D" and rows[0]["to_id"] == "D"


def test_matrix_csv_renders_unreachable_cells_as_blank():
    m = Matrix(ids=["a", "b"], coords=[(0, 0), (1, 1)], durations=[[0, math.inf], [1, 0]])
    text = matrix_to_csv(m, long_format=True)
    assert ",," in text


def test_matrix_json_uses_null_for_unreachable_cells():
    m = Matrix(ids=["a", "b"], coords=[(0, 0), (1, 1)], durations=[[0, math.inf], [1, 0]])
    payload = json.loads(matrix_to_json(m))
    assert payload["durations"][0][1] is None
    assert payload["distances"] is None


def test_matrix_dict_emits_lon_lat_coordinates():
    m = planar_matrix(POINTS)
    payload = matrix_to_dict(m)
    assert payload["coordinates"][0] == [m.coords[0][1], m.coords[0][0]]


# -- report ----------------------------------------------------------------


def test_plain_summary_lists_unassigned_reasons(solved):
    ctx, solution = solved
    solution.unassigned = [Unassigned("Z", UnassignedReason.NO_VEHICLE, "fleet full")]
    text = plain_summary(ctx, solution)
    assert "unassigned Z: no_vehicle - fleet full" in text
    assert "vehicles_used=1" in text


def test_summary_table_builds_without_error(solved):
    ctx, solution = solved
    assert summary_table(ctx, solution).row_count > 5


def test_unassigned_table_carries_a_suggested_fix():
    solution = Solution(unassigned=[Unassigned("Z", UnassignedReason.CAPACITY, "too heavy")])
    table = unassigned_table(solution)
    assert table.row_count == 1
    assert table.columns[3].header == "Suggested fix"


def test_render_prints_routes_and_unassigned(solved, capsys):
    from rich.console import Console

    ctx, solution = solved
    solution.unassigned = [Unassigned("Z", UnassignedReason.UNREACHABLE, "bad coords")]
    render(ctx, solution, console=Console(width=200), show_sequences=True)
    out = capsys.readouterr().out
    assert "Solution summary" in out
    assert "Unassigned stops" in out
    assert "unreachable" in out
