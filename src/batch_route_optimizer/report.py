"""Human-readable solution reports.

The per-vehicle table and — more importantly — the unassigned table with a reason
per stop are the output people actually read. Everything here works from an
already-computed :class:`Solution`, so ``report`` can be run against a saved JSON
solution without re-solving.
"""

from __future__ import annotations

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from .export import _totals
from .loaders import format_time
from .solver.solution import EvalContext, Solution, UnassignedReason

REASON_STYLES = {
    UnassignedReason.CAPACITY: "yellow",
    UnassignedReason.TIME_WINDOW: "magenta",
    UnassignedReason.UNREACHABLE: "red",
    UnassignedReason.NO_VEHICLE: "cyan",
    UnassignedReason.MAX_STOPS: "blue",
}

REASON_HINTS = {
    UnassignedReason.CAPACITY: "add capacity or split the demand",
    UnassignedReason.TIME_WINDOW: "widen the window or move the stop to another depot",
    UnassignedReason.UNREACHABLE: "check the coordinates and the routing graph extent",
    UnassignedReason.NO_VEHICLE: "add vehicles or extend shifts",
    UnassignedReason.MAX_STOPS: "raise max_stops for the fleet",
}


def summary_table(ctx: EvalContext, solution: Solution) -> Table:
    """Fleet-level totals."""
    totals = _totals(ctx, solution)
    table = Table(title="Solution summary", show_header=False, box=None, pad_edge=False)
    table.add_column("metric", style="bold")
    table.add_column("value", justify="right")
    table.add_row("Objective", solution.objective)
    table.add_row("Cost", f"{solution.cost:,.1f}")
    table.add_row("Vehicles used", str(totals["vehicles_used"]))
    table.add_row("Stops served", str(totals["stops_served"]))
    table.add_row("Stops unassigned", str(totals["stops_unassigned"]))
    table.add_row("Total travel", format_time(totals["total_travel_duration_s"]))
    table.add_row("Total distance", f"{totals['total_travel_distance_m'] / 1000:,.2f} km")
    table.add_row("Total waiting", format_time(totals["total_waiting_time_s"]))
    table.add_row("Mean utilisation", f"{totals['mean_utilisation'] * 100:.1f}%")
    table.add_row("Improving moves found", f"{solution.iterations:,}")
    table.add_row("Moves applied", f"{solution.moves_applied:,}")
    table.add_row("Elapsed", f"{solution.elapsed_s:.2f}s")
    table.add_row("Seed", str(solution.seed))
    return table


def routes_table(ctx: EvalContext, solution: Solution) -> Table:
    """One row per used vehicle."""
    table = Table(title="Routes")
    for name, justify in (
        ("Vehicle", "left"),
        ("Stops", "right"),
        ("Load", "right"),
        ("Cap", "right"),
        ("Util", "right"),
        ("Travel", "right"),
        ("Distance", "right"),
        ("Wait", "right"),
        ("Start", "right"),
        ("End", "right"),
    ):
        table.add_column(name, justify=justify)
    for route in solution.used_routes:
        m = ctx.metrics(route)
        cap = "-" if m.capacity == float("inf") else f"{m.capacity:g}"
        util = "-" if m.capacity == float("inf") else f"{m.utilisation * 100:.0f}%"
        table.add_row(
            route.vehicle_id,
            str(m.n_stops),
            f"{m.load:g}",
            cap,
            util,
            format_time(m.travel_duration_s),
            f"{m.travel_distance_m / 1000:,.1f} km",
            format_time(m.waiting_time_s),
            format_time(m.start_time_s),
            format_time(m.end_time_s),
        )
    return table


def unassigned_table(solution: Solution) -> Table:
    """One row per dropped stop, with the reason and a concrete next step."""
    table = Table(title="Unassigned stops")
    table.add_column("Stop")
    table.add_column("Reason")
    table.add_column("Detail")
    table.add_column("Suggested fix")
    for u in solution.unassigned:
        style = REASON_STYLES.get(u.reason, "white")
        table.add_row(
            u.stop_id,
            f"[{style}]{u.reason.value}[/{style}]",
            u.detail,
            REASON_HINTS.get(u.reason, ""),
        )
    return table


def render(
    ctx: EvalContext,
    solution: Solution,
    *,
    console: Console | None = None,
    show_sequences: bool = False,
) -> None:
    """Print the full report to ``console`` (a fresh one if not supplied)."""
    console = console or Console()
    console.print(summary_table(ctx, solution))
    console.print()
    console.print(routes_table(ctx, solution))
    if show_sequences:
        console.print()
        for route in solution.used_routes:
            console.print(
                Panel(
                    " → ".join(route.node_sequence()),
                    title=route.vehicle_id,
                    border_style="dim",
                )
            )
    if solution.unassigned:
        console.print()
        console.print(unassigned_table(solution))


def plain_summary(ctx: EvalContext, solution: Solution) -> str:
    """A one-line-per-metric summary for logs and CI output."""
    totals = _totals(ctx, solution)
    lines = [
        f"objective={solution.objective} cost={solution.cost:.1f}",
        f"vehicles_used={totals['vehicles_used']} stops_served={totals['stops_served']} "
        f"unassigned={totals['stops_unassigned']}",
        f"travel_s={totals['total_travel_duration_s']:.0f} "
        f"distance_km={totals['total_travel_distance_m'] / 1000:.2f}",
    ]
    for u in solution.unassigned:
        lines.append(f"unassigned {u.stop_id}: {u.reason.value} - {u.detail}")
    return "\n".join(lines)
