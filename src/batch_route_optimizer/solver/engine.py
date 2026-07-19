"""The solve entry point: construct, improve, re-insert, explain."""

from __future__ import annotations

import time
from collections.abc import Callable

from ..matrix import Matrix
from ..models import Problem, SolverOptions
from .feasibility import Violation
from .localsearch import SearchStats, improve
from .reasons import explain_unassigned
from .savings import build_initial_solution
from .solution import EvalContext, Solution


def try_insert_unassigned(ctx: EvalContext, solution: Solution) -> int:
    """Cheapest-insertion pass for stops the construction phase left out.

    Local search only rearranges what is already routed, so a stop dropped during
    construction would stay dropped forever. Running a cheapest-feasible-insertion
    sweep between construction and improvement — and again after it — recovers most
    of them, and the ones that survive are genuinely infeasible rather than unlucky.

    Returns the number of stops inserted.
    """
    served = set(solution.assigned_stop_ids)
    pending = [s.id for s in ctx.problem.stops if s.id not in served]
    inserted = 0
    for stop_id in pending:
        best_cost = float("inf")
        best: tuple[int, int] | None = None
        for r, route in enumerate(solution.routes):
            seq = route.node_sequence()
            for p in range(len(route.stops) + 1):
                delta = (
                    ctx.arc(seq[p], stop_id)
                    + ctx.arc(stop_id, seq[p + 1])
                    - ctx.arc(seq[p], seq[p + 1])
                )
                if delta >= best_cost:
                    continue
                candidate = route.copy()
                candidate.stops.insert(p, stop_id)
                if ctx.check(candidate) is Violation.NONE:
                    best_cost, best = delta, (r, p)
        if best is not None:
            solution.routes[best[0]].stops.insert(best[1], stop_id)
            inserted += 1
    return inserted


def solve(
    problem: Problem,
    matrix: Matrix,
    options: SolverOptions | None = None,
    *,
    clock: Callable[[], float] = time.monotonic,
) -> tuple[Solution, SearchStats]:
    """Solve a VRP instance against a pre-built matrix.

    The solver never touches the network — it only reads ``matrix`` — which is what
    makes it testable against hand-built instances with known optima.

    Returns the solution and the local-search statistics, so callers can tell a
    converged solve from one that ran out of time budget.
    """
    options = options or SolverOptions()
    ctx = EvalContext(problem, matrix, objective=options.objective)
    started = clock()

    solution = build_initial_solution(ctx, options)
    try_insert_unassigned(ctx, solution)
    solution.cost = ctx.solution_cost(solution)

    stats = improve(ctx, solution, options, clock=clock)
    if try_insert_unassigned(ctx, solution):
        # Improvement freed capacity or time; a second improvement pass is cheap
        # and stops the newly inserted stops from sitting in obviously bad places.
        stats = improve(ctx, solution, options, clock=clock)

    solution.unassigned = explain_unassigned(ctx, solution)
    solution.cost = ctx.solution_cost(solution)
    solution.elapsed_s = clock() - started
    solution.seed = options.seed
    solution.objective = options.objective
    return solution, stats


def evaluate(problem: Problem, matrix: Matrix, solution: Solution) -> EvalContext:
    """Rebuild an evaluation context for an existing solution (used by `report`)."""
    return EvalContext(problem, matrix, objective=solution.objective)
