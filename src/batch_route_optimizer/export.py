"""Writing solutions and matrices out as CSV, JSON and GeoJSON.

Three formats because three audiences: CSV goes into the dispatcher's
spreadsheet, JSON into whatever system consumes the plan, GeoJSON straight onto a
map for the sanity check that catches a bad geocode faster than any report.

Route geometry is optional and fetched lazily: asking the engine for one polyline
per vehicle is an extra round trip per route, which is not worth paying for when
the output is going into a spreadsheet.
"""

from __future__ import annotations

import csv
import io
import json
from typing import Any

from .clients.base import RoutingClient
from .loaders import format_time
from .matrix import Matrix
from .solver.solution import EvalContext, Solution

SOLUTION_CSV_COLUMNS = [
    "vehicle_id",
    "sequence",
    "node_id",
    "node_type",
    "lat",
    "lon",
    "arrival_s",
    "arrival_hms",
    "service_start_s",
    "departure_s",
    "wait_s",
    "demand",
    "cumulative_load",
    "leg_duration_s",
    "leg_distance_m",
]


def solution_to_rows(ctx: EvalContext, solution: Solution) -> list[dict[str, Any]]:
    """Flatten a solution into one row per visited node, depots included.

    Depot rows are kept because a plan that omits the return leg is not actionable
    — dispatchers need the finish time as much as the stop times.
    """
    rows: list[dict[str, Any]] = []
    for route in solution.used_routes:
        state = ctx.timing(route)
        seq = route.node_sequence()
        load = 0.0
        for pos, node_id in enumerate(seq):
            is_depot = node_id in ctx.depot_by_id
            demand = 0.0 if is_depot else ctx.demand(node_id)
            load += demand
            coord = ctx.depot_by_id[node_id].coord if is_depot else ctx.stop_by_id[node_id].coord
            leg_duration = ctx.travel(seq[pos - 1], node_id) if pos else 0.0
            leg_distance = ctx.metres(seq[pos - 1], node_id) if pos else 0.0
            rows.append(
                {
                    "vehicle_id": route.vehicle_id,
                    "sequence": pos,
                    "node_id": node_id,
                    "node_type": "depot" if is_depot else "stop",
                    "lat": coord[0],
                    "lon": coord[1],
                    "arrival_s": round(state.arrival[pos], 1),
                    "arrival_hms": format_time(state.arrival[pos]),
                    "service_start_s": round(state.start[pos], 1),
                    "departure_s": round(state.start[pos] + ctx.service(node_id), 1),
                    "wait_s": round(state.wait[pos], 1),
                    "demand": demand,
                    "cumulative_load": load,
                    "leg_duration_s": round(leg_duration, 1),
                    "leg_distance_m": round(leg_distance, 1),
                }
            )
    return rows


def solution_to_csv(ctx: EvalContext, solution: Solution) -> str:
    """Render the solution as a CSV document."""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=SOLUTION_CSV_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(solution_to_rows(ctx, solution))
    return buf.getvalue()


def solution_to_dict(ctx: EvalContext, solution: Solution) -> dict[str, Any]:
    """Full machine-readable solution, including per-route metrics and the reasons."""
    routes = []
    for route in solution.used_routes:
        m = ctx.metrics(route)
        state = ctx.timing(route)
        routes.append(
            {
                "vehicle_id": route.vehicle_id,
                "start_depot": route.start_depot,
                "end_depot": route.end_depot,
                "stops": list(route.stops),
                "n_stops": m.n_stops,
                "load": m.load,
                "capacity": None if m.capacity == float("inf") else m.capacity,
                "utilisation": round(m.utilisation, 4),
                "travel_duration_s": round(m.travel_duration_s, 1),
                "travel_distance_m": round(m.travel_distance_m, 1),
                "service_time_s": round(m.service_time_s, 1),
                "waiting_time_s": round(m.waiting_time_s, 1),
                "start_time_s": round(m.start_time_s, 1),
                "end_time_s": round(m.end_time_s, 1),
                "total_duration_s": round(m.total_duration_s, 1),
                "feasible": m.feasible,
                "arrivals": [
                    {"node_id": n, "arrival_s": round(a, 1), "arrival_hms": format_time(a)}
                    for n, a in zip(route.node_sequence(), state.arrival, strict=True)
                ],
            }
        )
    totals = _totals(ctx, solution)
    return {
        "objective": solution.objective,
        "cost": round(solution.cost, 3),
        "seed": solution.seed,
        "iterations": solution.iterations,
        "moves_applied": solution.moves_applied,
        "elapsed_s": round(solution.elapsed_s, 4),
        "summary": totals,
        "routes": routes,
        "unassigned": [
            {"stop_id": u.stop_id, "reason": u.reason.value, "detail": u.detail}
            for u in solution.unassigned
        ],
    }


def _totals(ctx: EvalContext, solution: Solution) -> dict[str, Any]:
    metrics = [ctx.metrics(r) for r in solution.used_routes]
    return {
        "vehicles_used": len(metrics),
        "stops_served": sum(m.n_stops for m in metrics),
        "stops_unassigned": len(solution.unassigned),
        "total_travel_duration_s": round(sum(m.travel_duration_s for m in metrics), 1),
        "total_travel_distance_m": round(sum(m.travel_distance_m for m in metrics), 1),
        "total_waiting_time_s": round(sum(m.waiting_time_s for m in metrics), 1),
        "total_load": round(sum(m.load for m in metrics), 4),
        "mean_utilisation": (
            round(sum(m.utilisation for m in metrics) / len(metrics), 4) if metrics else 0.0
        ),
    }


def solution_to_json(ctx: EvalContext, solution: Solution, *, indent: int = 2) -> str:
    return json.dumps(solution_to_dict(ctx, solution), indent=indent, sort_keys=False)


async def route_geometries(
    ctx: EvalContext,
    solution: Solution,
    client: RoutingClient | None,
    *,
    profile: str = "driving",
) -> dict[str, list[tuple[float, float]]]:
    """Fetch a road-following polyline per route, falling back to straight legs.

    A failed geometry request must not lose the plan, so any routing error
    degrades to the straight-line waypoint sequence rather than propagating.
    """
    out: dict[str, list[tuple[float, float]]] = {}
    for route in solution.used_routes:
        waypoints = [
            ctx.depot_by_id[n].coord if n in ctx.depot_by_id else ctx.stop_by_id[n].coord
            for n in route.node_sequence()
        ]
        if client is None:
            out[route.vehicle_id] = waypoints
            continue
        try:
            out[route.vehicle_id] = await client.route_geometry(waypoints, profile=profile)
        except Exception:  # noqa: BLE001 - geometry is cosmetic; never fail the export
            out[route.vehicle_id] = waypoints
    return out


def solution_to_geojson(
    ctx: EvalContext,
    solution: Solution,
    *,
    geometries: dict[str, list[tuple[float, float]]] | None = None,
    include_stops: bool = True,
) -> dict[str, Any]:
    """Build a FeatureCollection: one LineString per route, plus optional stop points.

    Unassigned stops are included as points carrying their reason, so the map shows
    both the plan and what fell out of it.
    """
    features: list[dict[str, Any]] = []
    for route in solution.used_routes:
        m = ctx.metrics(route)
        coords = (geometries or {}).get(route.vehicle_id)
        if coords is None:
            coords = [
                ctx.depot_by_id[n].coord if n in ctx.depot_by_id else ctx.stop_by_id[n].coord
                for n in route.node_sequence()
            ]
        features.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[lon, lat] for lat, lon in coords],
                },
                "properties": {
                    "vehicle_id": route.vehicle_id,
                    "n_stops": m.n_stops,
                    "load": m.load,
                    "utilisation": round(m.utilisation, 4),
                    "travel_duration_s": round(m.travel_duration_s, 1),
                    "travel_distance_m": round(m.travel_distance_m, 1),
                    "stops": list(route.stops),
                },
            }
        )
    if include_stops:
        unassigned = {u.stop_id: u for u in solution.unassigned}
        for route in solution.used_routes:
            state = ctx.timing(route)
            for pos, node_id in enumerate(route.node_sequence()):
                if node_id in ctx.depot_by_id:
                    continue
                stop = ctx.stop_by_id[node_id]
                features.append(
                    _point_feature(
                        stop.lat,
                        stop.lon,
                        {
                            "stop_id": node_id,
                            "vehicle_id": route.vehicle_id,
                            "sequence": pos,
                            "assigned": True,
                            "arrival_s": round(state.arrival[pos], 1),
                            "arrival_hms": format_time(state.arrival[pos]),
                            "demand": stop.demand,
                        },
                    )
                )
        for stop_id, u in unassigned.items():
            stop = ctx.stop_by_id[stop_id]
            features.append(
                _point_feature(
                    stop.lat,
                    stop.lon,
                    {
                        "stop_id": stop_id,
                        "assigned": False,
                        "reason": u.reason.value,
                        "detail": u.detail,
                        "demand": stop.demand,
                    },
                )
            )
        for depot in ctx.problem.depots:
            features.append(
                _point_feature(depot.lat, depot.lon, {"depot_id": depot.id, "node_type": "depot"})
            )
    return {"type": "FeatureCollection", "features": features}


def _point_feature(lat: float, lon: float, properties: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "Feature",
        "geometry": {"type": "Point", "coordinates": [lon, lat]},
        "properties": properties,
    }


# -- matrix exports --------------------------------------------------------


def matrix_to_csv(matrix: Matrix, *, long_format: bool = False) -> str:
    """Render a matrix as a wide grid, or as one row per ordered pair.

    Long format is the one you want for anything downstream — wide matrices become
    unusable past a few dozen nodes and cannot carry both duration and distance.
    """
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    if long_format:
        writer.writerow(["from_id", "to_id", "duration_s", "distance_m"])
        for a, b, dur, dist in matrix.iter_pairs():
            writer.writerow([a, b, _num(dur), _num(dist)])
        return buf.getvalue()
    writer.writerow(["from_id", *matrix.ids])
    for i, a in enumerate(matrix.ids):
        writer.writerow([a, *(_num(v) for v in matrix.durations[i])])
    return buf.getvalue()


def matrix_to_dict(matrix: Matrix) -> dict[str, Any]:
    """JSON-safe matrix payload; unreachable cells become ``null``, not ``Infinity``."""
    return {
        "profile": matrix.profile,
        "ids": list(matrix.ids),
        "coordinates": [[lon, lat] for lat, lon in matrix.coords],
        "durations": [[_null(v) for v in row] for row in matrix.durations],
        "distances": (
            None
            if matrix.distances is None
            else [[_null(v) for v in row] for row in matrix.distances]
        ),
    }


def matrix_to_json(matrix: Matrix, *, indent: int = 2) -> str:
    return json.dumps(matrix_to_dict(matrix), indent=indent)


def _num(value: float) -> str:
    """Unreachable renders as an empty cell — spreadsheets choke on ``inf``."""
    return "" if value == float("inf") else f"{value:.1f}"


def _null(value: float) -> float | None:
    return None if value == float("inf") else round(value, 1)
