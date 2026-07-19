"""Time-window feasibility with forward time slack.

The naive way to check whether a route still respects its time windows after a
move is to re-simulate the whole route: O(n) per candidate move, and local search
evaluates millions of candidates. Savelsbergh's *forward time slack* lets you
answer "can this route absorb a delay of δ at position k?" in O(1) from arrays
built by one forward and one backward pass.

For a route with service start times ``b_j``, latest starts ``l_j`` and waiting
times ``W``, the slack at position ``k`` is

    F_k = min_{j >= k} ( sum_{i=k+1..j} wait_i + (l_j - b_j) )

which is exactly the largest delay that can be pushed onto the departure at ``k``
without making any later node late — waiting time downstream absorbs part of it.
The recurrence ``F_k = min(l_k - b_k, wait_{k+1} + F_{k+1})`` computes all of them
in one backward sweep.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from ..models import TimeWindow


class Violation(StrEnum):
    """Why a candidate route is not servable."""

    NONE = "none"
    CAPACITY = "capacity"
    TIME_WINDOW = "time_window"
    SHIFT = "shift"
    UNREACHABLE = "unreachable"
    MAX_STOPS = "max_stops"


@dataclass(slots=True)
class TimeState:
    """Per-position timing for one node sequence.

    All arrays are indexed by position in the sequence, including the depot nodes
    at either end, so position arithmetic in the local search never has to add or
    subtract an offset.
    """

    arrival: list[float]
    start: list[float]
    wait: list[float]
    slack: list[float]
    feasible: bool
    violation: Violation
    violation_position: int | None

    @property
    def finish_time(self) -> float:
        """Clock time at which the last node in the sequence is departed."""
        return self.start[-1] if self.start else 0.0

    @property
    def total_wait(self) -> float:
        return sum(self.wait)

    def can_delay(self, position: int, delta: float) -> bool:
        """True if departure at ``position`` may slip by ``delta`` seconds.

        This is the O(1) query the whole module exists for.
        """
        if not self.feasible:
            return False
        if delta <= 0:
            return True
        return delta <= self.slack[position] + 1e-9


def evaluate_sequence(
    travel: list[float],
    service: list[float],
    windows: list[TimeWindow],
    *,
    start_time: float = 0.0,
) -> TimeState:
    """Forward-simulate a node sequence and compute its slack profile.

    Args:
        travel: ``travel[k]`` is the travel time into node ``k``; ``travel[0]`` is
            ignored (there is nothing before the first node).
        service: dwell time at each node.
        windows: hard service windows, one per node.
        start_time: earliest time the vehicle may depart the first node.

    Returns:
        A :class:`TimeState`. When infeasible the arrays are still fully populated
        up to the failure so callers can report *which* stop broke, which is the
        difference between a useful error and "infeasible".
    """
    n = len(travel)
    if not (n == len(service) == len(windows)):
        raise ValueError(
            f"travel/service/windows length mismatch: {n}/{len(service)}/{len(windows)}"
        )
    if n == 0:
        return TimeState([], [], [], [], True, Violation.NONE, None)

    arrival = [0.0] * n
    start = [0.0] * n
    wait = [0.0] * n
    violation = Violation.NONE
    violation_position: int | None = None

    arrival[0] = start_time
    start[0] = max(arrival[0], windows[0].start)
    wait[0] = start[0] - arrival[0]
    if start[0] > windows[0].end:
        violation, violation_position = Violation.TIME_WINDOW, 0

    for k in range(1, n):
        leg = travel[k]
        if leg == float("inf"):
            return TimeState(arrival, start, wait, [0.0] * n, False, Violation.UNREACHABLE, k)
        arrival[k] = start[k - 1] + service[k - 1] + leg
        start[k] = max(arrival[k], windows[k].start)
        wait[k] = start[k] - arrival[k]
        if start[k] > windows[k].end and violation is Violation.NONE:
            violation, violation_position = Violation.TIME_WINDOW, k

    slack = [0.0] * n
    slack[n - 1] = windows[n - 1].end - start[n - 1]
    for k in range(n - 2, -1, -1):
        slack[k] = min(windows[k].end - start[k], wait[k + 1] + slack[k + 1])

    feasible = violation is Violation.NONE
    return TimeState(arrival, start, wait, slack, feasible, violation, violation_position)


def latest_feasible_start(
    travel: list[float],
    service: list[float],
    windows: list[TimeWindow],
    *,
    start_time: float = 0.0,
) -> float | None:
    """Latest departure time from the first node that keeps the sequence feasible.

    Equivalent to ``start_time + F_0`` when the sequence is feasible at
    ``start_time``. Exposed separately because schedulers frequently want to
    depart as late as possible (less waiting at the kerb, later loading cut-off).
    """
    state = evaluate_sequence(travel, service, windows, start_time=start_time)
    if not state.feasible:
        return None
    return state.start[0] + state.slack[0]


def concat_feasible(
    prefix: TimeState,
    prefix_pos: int,
    link_cost: float,
    suffix: TimeState,
    suffix_pos: int,
) -> bool:
    """O(1) feasibility test for splicing a suffix onto a prefix.

    Args:
        prefix: timing of the leading sequence.
        prefix_pos: position in ``prefix`` after which the splice happens.
        link_cost: service time at ``prefix_pos`` plus travel to the suffix's
            first node — i.e. everything between the two service starts.
        suffix: timing of the trailing sequence, evaluated independently.
        suffix_pos: position in ``suffix`` where it is attached.

    The splice is feasible iff the induced shift is within the suffix's forward
    slack. A *negative* shift — arriving earlier than the suffix assumed — is
    always feasible, because waiting at the kerb is permitted.
    """
    if not (prefix.feasible and suffix.feasible):
        return False
    if link_cost == float("inf"):
        return False
    new_arrival = prefix.start[prefix_pos] + link_cost
    shift = new_arrival - suffix.arrival[suffix_pos]
    return shift <= 0 or suffix.can_delay(suffix_pos, shift)
