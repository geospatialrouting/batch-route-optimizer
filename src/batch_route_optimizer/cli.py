"""Command line interface: ``solve``, ``matrix``, ``validate`` and ``report``."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import click
from rich.console import Console
from rich.table import Table

from . import export as exporters
from . import report as reporting
from .cache import MatrixCache
from .clients import DEFAULT_BASE_URLS, RoutingError, build_client
from .clients.base import RoutingClient
from .clients.retry import RetryPolicy
from .loaders import LoadError, load_problem, load_stops
from .matrix import Matrix, MatrixBuilder, expected_block_count, max_block_side
from .models import Problem, SolverOptions
from .solver.engine import solve as solve_vrp
from .solver.solution import EvalContext, Solution, Unassigned, UnassignedReason

DOCS_URL = (
    "https://www.geospatialrouting.com/routing-api-automation-fleet-integration/"
    "async-route-matrix-automation/"
)

console = Console(stderr=True)
out_console = Console()


def _engine_options(fn):
    """Options shared by every command that talks to a routing engine."""
    fn = click.option(
        "--engine",
        type=click.Choice(["osrm", "valhalla", "fake"]),
        default="osrm",
        show_default=True,
        help="Routing engine to query. 'fake' uses offline haversine estimates.",
    )(fn)
    fn = click.option("--url", default=None, help="Base URL of the routing engine.")(fn)
    fn = click.option(
        "--profile", default="driving", show_default=True, help="Routing profile / costing model."
    )(fn)
    fn = click.option(
        "--concurrency",
        type=click.IntRange(min=1),
        default=8,
        show_default=True,
        help="Maximum simultaneous table requests.",
    )(fn)
    fn = click.option(
        "--max-table-coordinates",
        type=click.IntRange(min=2),
        default=None,
        help="Coordinate limit of one table request (OSRM --max-table-size). "
        "Defaults to 100 for OSRM, 50 for Valhalla.",
    )(fn)
    fn = click.option(
        "--block-size",
        type=click.IntRange(min=1),
        default=None,
        help="Force a matrix block side instead of deriving it from the coordinate limit.",
    )(fn)
    fn = click.option(
        "--cache-dir",
        type=click.Path(file_okay=False, path_type=Path),
        default=None,
        help="Directory for the on-disk matrix block cache.",
    )(fn)
    fn = click.option(
        "--no-cache", is_flag=True, default=False, help="Disable the matrix block cache."
    )(fn)
    return click.option(
        "--retries",
        type=click.IntRange(min=1),
        default=4,
        show_default=True,
        help="Total attempts per table request (1 disables retrying).",
    )(fn)


def _make_builder(
    *,
    engine: str,
    url: str | None,
    concurrency: int,
    max_table_coordinates: int | None,
    block_size: int | None,
    cache_dir: Path | None,
    no_cache: bool,
    retries: int,
    seed: int,
) -> tuple[RoutingClient, MatrixBuilder]:
    client = build_client(
        engine,
        url,
        max_table_coordinates=max_table_coordinates,
        retry=RetryPolicy(attempts=retries),
        seed=seed,
    )
    cache = None
    if not no_cache:
        directory = cache_dir or Path(".route-matrix-cache")
        cache = MatrixCache(directory, namespace=url or DEFAULT_BASE_URLS.get(engine, engine))
    builder = MatrixBuilder(client, concurrency=concurrency, block_side=block_size, cache=cache)
    return client, builder


def _problem_nodes(problem: Problem) -> tuple[list[str], list[tuple[float, float]]]:
    ids = [d.id for d in problem.depots] + [s.id for s in problem.stops]
    coords = [d.coord for d in problem.depots] + [s.coord for s in problem.stops]
    return ids, coords


async def _build_matrix(builder: MatrixBuilder, problem: Problem) -> Matrix:
    ids, coords = _problem_nodes(problem)
    return await builder.build(ids, coords, profile=problem.profile)


def _fail(message: str, code: int = 2) -> None:
    console.print(f"[bold red]error:[/bold red] {message}")
    raise SystemExit(code)


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(package_name="batch-route-optimizer")
def main() -> None:
    """Batch routing and VRP solving over a local OSRM or Valhalla instance.

    Build chunked, concurrent distance matrices; solve capacitated,
    time-windowed vehicle routing problems; export CSV, JSON and GeoJSON.
    """


# -- solve -----------------------------------------------------------------


@main.command()
@click.option(
    "--stops",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Stops file (.csv, .json or .geojson).",
)
@click.option(
    "--depots",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Depots file. If omitted, rows with type=depot in the stops file are used.",
)
@click.option(
    "--vehicles",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Fleet file. If omitted, one uncapacitated vehicle is assumed.",
)
@_engine_options
@click.option("--seed", type=int, default=0, show_default=True, help="Deterministic RNG seed.")
@click.option(
    "--time-budget",
    type=float,
    default=5.0,
    show_default=True,
    help="Seconds of local-search improvement.",
)
@click.option(
    "--strategy",
    type=click.Choice(["first", "best"]),
    default="best",
    show_default=True,
    help="Local-search acceptance rule.",
)
@click.option(
    "--objective",
    type=click.Choice(["duration", "distance"]),
    default="duration",
    show_default=True,
)
@click.option(
    "--savings-lambda",
    type=click.FloatRange(0.0, 3.0),
    default=1.0,
    show_default=True,
    help="Route-shape parameter; >1 favours rounder routes.",
)
@click.option("--max-vehicles", type=click.IntRange(min=1), default=None)
@click.option(
    "--out",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Directory to write solution.csv, solution.json and solution.geojson into.",
)
@click.option(
    "--geometry",
    is_flag=True,
    default=False,
    help="Fetch real road geometry for the GeoJSON export (one extra request per route).",
)
@click.option(
    "--show-sequences", is_flag=True, default=False, help="Print each route's stop order."
)
@click.option("--quiet", is_flag=True, default=False, help="Print the plain summary only.")
def solve(
    stops: Path,
    depots: Path | None,
    vehicles: Path | None,
    engine: str,
    url: str | None,
    profile: str,
    concurrency: int,
    max_table_coordinates: int | None,
    block_size: int | None,
    cache_dir: Path | None,
    no_cache: bool,
    retries: int,
    seed: int,
    time_budget: float,
    strategy: str,
    objective: str,
    savings_lambda: float,
    max_vehicles: int | None,
    out: Path | None,
    geometry: bool,
    show_sequences: bool,
    quiet: bool,
) -> None:
    """Solve a vehicle routing problem and export the plan."""
    problem = _load(stops, depots, vehicles, profile)
    options = SolverOptions(
        seed=seed,
        time_budget_s=time_budget,
        strategy=strategy,  # type: ignore[arg-type]
        objective=objective,  # type: ignore[arg-type]
        savings_lambda=savings_lambda,
        max_vehicles=max_vehicles,
    )
    client, builder = _make_builder(
        engine=engine,
        url=url,
        concurrency=concurrency,
        max_table_coordinates=max_table_coordinates,
        block_size=block_size,
        cache_dir=cache_dir,
        no_cache=no_cache,
        retries=retries,
        seed=seed,
    )

    async def run() -> tuple[Matrix, Solution, dict[str, list[tuple[float, float]]]]:
        try:
            matrix = await _build_matrix(builder, problem)
            solution, _ = solve_vrp(problem, matrix, options)
            ctx_local = EvalContext(problem, matrix, objective=objective)
            geoms = (
                await exporters.route_geometries(
                    ctx_local, solution, client if geometry else None, profile=profile
                )
                if out
                else {}
            )
            return matrix, solution, geoms
        finally:
            await client.aclose()

    try:
        matrix, solution, geoms = asyncio.run(run())
    except RoutingError as exc:
        _fail(str(exc))
        return
    ctx = EvalContext(problem, matrix, objective=objective)

    if quiet:
        click.echo(reporting.plain_summary(ctx, solution))
    else:
        console.print(
            f"[dim]matrix: {matrix.size}x{matrix.size} nodes, "
            f"{builder.stats.blocks_planned} block(s), "
            f"{builder.stats.blocks_from_cache} from cache[/dim]"
        )
        reporting.render(ctx, solution, console=out_console, show_sequences=show_sequences)

    if out:
        out.mkdir(parents=True, exist_ok=True)
        (out / "solution.csv").write_text(
            exporters.solution_to_csv(ctx, solution), encoding="utf-8"
        )
        (out / "solution.json").write_text(
            exporters.solution_to_json(ctx, solution), encoding="utf-8"
        )
        (out / "solution.geojson").write_text(
            json.dumps(exporters.solution_to_geojson(ctx, solution, geometries=geoms), indent=2),
            encoding="utf-8",
        )
        console.print(f"[green]wrote[/green] {out}/solution.{{csv,json,geojson}}")

    if solution.unassigned:
        raise SystemExit(3)


# -- matrix ----------------------------------------------------------------


@main.command(
    epilog=(
        f"Background on chunking and concurrency for large origin/destination matrices: {DOCS_URL}"
    )
)
@click.option(
    "--stops",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Points for a full square matrix.",
)
@click.option(
    "--sources",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Origins for a rectangular many-to-many matrix.",
)
@click.option(
    "--targets",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Destinations for a rectangular many-to-many matrix.",
)
@_engine_options
@click.option("--seed", type=int, default=0, show_default=True)
@click.option(
    "--format",
    "fmt",
    type=click.Choice(["wide", "long", "json"]),
    default="long",
    show_default=True,
    help="wide = duration grid; long = one row per pair; json = full payload.",
)
@click.option(
    "--out", type=click.Path(dir_okay=False, path_type=Path), default=None, help="Output file."
)
@click.option(
    "--dry-run",
    is_flag=True,
    default=False,
    help="Report the request plan (block size and count) without querying anything.",
)
def matrix(
    stops: Path | None,
    sources: Path | None,
    targets: Path | None,
    engine: str,
    url: str | None,
    profile: str,
    concurrency: int,
    max_table_coordinates: int | None,
    block_size: int | None,
    cache_dir: Path | None,
    no_cache: bool,
    retries: int,
    seed: int,
    fmt: str,
    out: Path | None,
    dry_run: bool,
) -> None:
    """Build a distance/duration matrix without solving anything."""
    if stops is None and not (sources and targets):
        _fail("give --stops for a square matrix, or both --sources and --targets")
    try:
        src_stops = load_stops(sources) if sources else load_stops(stops)  # type: ignore[arg-type]
        tgt_stops = load_stops(targets) if targets else src_stops
    except LoadError as exc:
        _fail(str(exc))
        return

    client, builder = _make_builder(
        engine=engine,
        url=url,
        concurrency=concurrency,
        max_table_coordinates=max_table_coordinates,
        block_size=block_size,
        cache_dir=cache_dir,
        no_cache=no_cache,
        retries=retries,
        seed=seed,
    )

    if dry_run:
        side = builder.block_side
        n = expected_block_count(len(src_stops), len(tgt_stops), side)
        limit = client.capabilities.max_table_coordinates
        console.print(
            f"{len(src_stops)}x{len(tgt_stops)} = {len(src_stops) * len(tgt_stops):,} cells; "
            f"engine limit {limit} coordinates/request -> block side "
            f"{max_block_side(limit)} (using {side}); {n:,} request(s) at concurrency "
            f"{concurrency}"
        )
        return

    async def run() -> Any:
        try:
            if targets and sources:
                durations, distances = await builder.build_rectangular(
                    [s.coord for s in src_stops],
                    [s.coord for s in tgt_stops],
                    profile=profile,
                )
                return ("rect", durations, distances)
            built = await builder.build(
                [s.id for s in src_stops], [s.coord for s in src_stops], profile=profile
            )
            return ("square", built, None)
        finally:
            await client.aclose()

    try:
        kind, first, second = asyncio.run(run())
    except RoutingError as exc:
        _fail(str(exc))
        return

    if kind == "square":
        payload = _render_matrix(first, fmt)
    else:
        payload = _render_rectangular(src_stops, tgt_stops, first, second, fmt)

    if out:
        out.write_text(payload, encoding="utf-8")
        console.print(
            f"[green]wrote[/green] {out} "
            f"({builder.stats.blocks_fetched} fetched, {builder.stats.blocks_from_cache} cached)"
        )
    else:
        click.echo(payload)


def _render_matrix(m: Matrix, fmt: str) -> str:
    if fmt == "json":
        return exporters.matrix_to_json(m)
    return exporters.matrix_to_csv(m, long_format=fmt == "long")


def _render_rectangular(
    src_stops: list[Any],
    tgt_stops: list[Any],
    durations: list[list[float]],
    distances: list[list[float]] | None,
    fmt: str,
) -> str:
    import csv as _csv
    import io as _io

    if fmt == "json":
        return json.dumps(
            {
                "sources": [s.id for s in src_stops],
                "targets": [t.id for t in tgt_stops],
                "durations": [[None if v == float("inf") else v for v in row] for row in durations],
                "distances": (
                    None
                    if distances is None
                    else [[None if v == float("inf") else v for v in row] for row in distances]
                ),
            },
            indent=2,
        )
    buf = _io.StringIO()
    writer = _csv.writer(buf, lineterminator="\n")
    if fmt == "wide":
        writer.writerow(["from_id", *(t.id for t in tgt_stops)])
        for i, s in enumerate(src_stops):
            writer.writerow([s.id, *(exporters._num(v) for v in durations[i])])
        return buf.getvalue()
    writer.writerow(["from_id", "to_id", "duration_s", "distance_m"])
    for i, s in enumerate(src_stops):
        for j, t in enumerate(tgt_stops):
            dist = distances[i][j] if distances else float("inf")
            writer.writerow([s.id, t.id, exporters._num(durations[i][j]), exporters._num(dist)])
    return buf.getvalue()


# -- validate --------------------------------------------------------------


@main.command()
@click.option(
    "--stops", required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path)
)
@click.option(
    "--depots", type=click.Path(exists=True, dir_okay=False, path_type=Path), default=None
)
@click.option(
    "--vehicles", type=click.Path(exists=True, dir_okay=False, path_type=Path), default=None
)
@click.option("--profile", default="driving", show_default=True)
def validate(stops: Path, depots: Path | None, vehicles: Path | None, profile: str) -> None:
    """Check input files without contacting a routing engine.

    Reports structural problems (bad coordinates, duplicate ids, inverted windows)
    and the obvious global infeasibilities — total demand above total capacity,
    windows that close before any shift opens — so you find them in seconds rather
    than after a long matrix build.
    """
    problem = _load(stops, depots, vehicles, profile)
    warnings: list[str] = []
    if problem.total_capacity < problem.total_demand:
        warnings.append(
            f"total demand {problem.total_demand:g} exceeds total fleet capacity "
            f"{problem.total_capacity:g}; some stops will be unassignable"
        )
    latest_shift_end = max(v.shift.end for v in problem.vehicles)
    earliest_shift_start = min(v.shift.start for v in problem.vehicles)
    for stop in problem.stops:
        if stop.window.end < earliest_shift_start:
            warnings.append(
                f"stop {stop.id}: window closes at {stop.window.end:g}s, before the earliest "
                f"shift starts at {earliest_shift_start:g}s"
            )
        if stop.window.start > latest_shift_end:
            warnings.append(
                f"stop {stop.id}: window opens at {stop.window.start:g}s, after the last "
                f"shift ends at {latest_shift_end:g}s"
            )
        if stop.demand > max(v.capacity for v in problem.vehicles):
            warnings.append(
                f"stop {stop.id}: demand {stop.demand:g} exceeds every vehicle's capacity"
            )

    table = Table(title="Input summary", show_header=False, box=None)
    table.add_column("k", style="bold")
    table.add_column("v", justify="right")
    table.add_row("Depots", str(len(problem.depots)))
    table.add_row("Vehicles (expanded)", str(len(problem.expanded_vehicles())))
    table.add_row("Stops", str(len(problem.stops)))
    table.add_row("Total demand", f"{problem.total_demand:g}")
    table.add_row("Total capacity", f"{problem.total_capacity:g}")
    table.add_row("Matrix nodes", str(len(problem.depots) + len(problem.stops)))
    out_console.print(table)

    if warnings:
        out_console.print()
        for w in warnings:
            out_console.print(f"[yellow]warning:[/yellow] {w}")
        raise SystemExit(1)
    out_console.print("\n[green]inputs are valid[/green]")


# -- report ----------------------------------------------------------------


@main.command()
@click.argument("solution_json", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--show-sequences", is_flag=True, default=False)
def report(solution_json: Path, show_sequences: bool) -> None:
    """Re-render a saved ``solution.json`` without re-solving."""
    try:
        payload = json.loads(solution_json.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        _fail(f"{solution_json} is not valid JSON: {exc}")
        return
    if "routes" not in payload or "summary" not in payload:
        _fail(f"{solution_json} does not look like a solution written by `solve`")
    _render_saved(payload, show_sequences=show_sequences)


def _render_saved(payload: dict[str, Any], *, show_sequences: bool) -> None:
    summary = payload["summary"]
    table = Table(title="Solution summary", show_header=False, box=None)
    table.add_column("k", style="bold")
    table.add_column("v", justify="right")
    table.add_row("Objective", str(payload.get("objective", "duration")))
    table.add_row("Cost", f"{payload.get('cost', 0.0):,.1f}")
    for key, value in summary.items():
        table.add_row(key.replace("_", " ").capitalize(), f"{value:,}")
    out_console.print(table)

    routes = Table(title="Routes")
    for name in ("Vehicle", "Stops", "Load", "Util", "Travel s", "Distance km", "Wait s"):
        routes.add_column(name, justify="right" if name != "Vehicle" else "left")
    for r in payload["routes"]:
        routes.add_row(
            r["vehicle_id"],
            str(r["n_stops"]),
            f"{r['load']:g}",
            f"{r['utilisation'] * 100:.0f}%",
            f"{r['travel_duration_s']:,.0f}",
            f"{r['travel_distance_m'] / 1000:,.1f}",
            f"{r['waiting_time_s']:,.0f}",
        )
    out_console.print()
    out_console.print(routes)

    if show_sequences:
        for r in payload["routes"]:
            out_console.print(
                f"[bold]{r['vehicle_id']}[/bold]: "
                + " → ".join([r["start_depot"], *r["stops"], r["end_depot"]])
            )

    if payload.get("unassigned"):
        rebuilt = Solution(
            unassigned=[
                Unassigned(u["stop_id"], UnassignedReason(u["reason"]), u["detail"])
                for u in payload["unassigned"]
            ]
        )
        out_console.print()
        out_console.print(reporting.unassigned_table(rebuilt))


def _load(stops: Path, depots: Path | None, vehicles: Path | None, profile: str) -> Problem:
    try:
        return load_problem(stops=stops, depots=depots, vehicles=vehicles, profile=profile)
    except LoadError as exc:
        _fail(str(exc))
    except ValueError as exc:
        _fail(str(exc))
    raise SystemExit(2)  # pragma: no cover - _fail already exits


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
