"""Time-window feasibility, including forward slack checked against a slow reference."""

from __future__ import annotations

import pytest

from batch_route_optimizer.models import TimeWindow
from batch_route_optimizer.solver.feasibility import (
    Violation,
    concat_feasible,
    evaluate_sequence,
    latest_feasible_start,
)

UNBOUNDED = TimeWindow(start=0.0, end=1e9)


def w(start: float, end: float) -> TimeWindow:
    return TimeWindow(start=start, end=end)


def reference_feasible(travel, service, windows, start_time) -> bool:
    """Deliberately naive simulator used as the oracle for the fast implementation."""
    t = start_time
    for k in range(len(travel)):
        if k:
            if travel[k] == float("inf"):
                return False
            t = t + service[k - 1] + travel[k]
        t = max(t, windows[k].start)
        if t > windows[k].end:
            return False
    return True


def reference_max_delay(travel, service, windows, start_time, hi=100000.0) -> float:
    """Largest feasible departure delay, found by bisection on the naive simulator."""
    if not reference_feasible(travel, service, windows, start_time):
        return -1.0
    lo = 0.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if reference_feasible(travel, service, windows, start_time + mid):
            lo = mid
        else:
            hi = mid
    return lo


def test_waiting_is_recorded_when_arriving_early():
    state = evaluate_sequence([0, 100], [0, 0], [UNBOUNDED, w(500, 900)])
    assert state.feasible
    assert state.arrival[1] == 100
    assert state.start[1] == 500
    assert state.wait[1] == 400
    assert state.total_wait == 400


def test_service_time_pushes_the_next_arrival():
    state = evaluate_sequence([0, 100, 100], [60, 60, 0], [UNBOUNDED] * 3)
    assert state.arrival[1] == 160
    assert state.arrival[2] == 320


def test_late_arrival_is_flagged_with_its_position():
    state = evaluate_sequence([0, 100, 100], [0, 0, 0], [UNBOUNDED, UNBOUNDED, w(0, 150)])
    assert not state.feasible
    assert state.violation is Violation.TIME_WINDOW
    assert state.violation_position == 2


def test_arrival_exactly_on_the_window_close_is_feasible():
    state = evaluate_sequence([0, 100], [0, 0], [UNBOUNDED, w(0, 100)])
    assert state.feasible


def test_arrival_one_second_late_is_infeasible():
    state = evaluate_sequence([0, 101], [0, 0], [UNBOUNDED, w(0, 100)])
    assert not state.feasible


def test_zero_width_window_hit_exactly_is_feasible():
    state = evaluate_sequence([0, 100], [0, 0], [UNBOUNDED, w(100, 100)])
    assert state.feasible


def test_unreachable_leg_short_circuits_as_unreachable():
    state = evaluate_sequence([0, float("inf")], [0, 0], [UNBOUNDED, UNBOUNDED])
    assert not state.feasible
    assert state.violation is Violation.UNREACHABLE
    assert state.violation_position == 1


def test_mismatched_input_lengths_are_rejected():
    with pytest.raises(ValueError, match="length mismatch"):
        evaluate_sequence([0, 1], [0], [UNBOUNDED, UNBOUNDED])


def test_empty_sequence_is_trivially_feasible():
    assert evaluate_sequence([], [], []).feasible


@pytest.mark.parametrize(
    ("travel", "service", "windows"),
    [
        ([0, 100, 100, 100], [10, 10, 10, 0], [UNBOUNDED, w(0, 5000), w(0, 5000), w(0, 5000)]),
        ([0, 100, 100, 100], [10, 10, 10, 0], [UNBOUNDED, w(500, 600), w(0, 5000), w(0, 900)]),
        ([0, 300, 50, 400], [30, 60, 15, 0], [UNBOUNDED, w(200, 1200), w(400, 1500), w(0, 3000)]),
        ([0, 60, 60, 60], [0, 0, 0, 0], [w(0, 100), w(0, 200), w(0, 200), w(0, 200)]),
        ([0, 10], [5, 0], [UNBOUNDED, w(0, 20)]),
    ],
)
def test_forward_slack_matches_the_slow_reference(travel, service, windows):
    state = evaluate_sequence(travel, service, windows)
    assert state.feasible
    expected = reference_max_delay(travel, service, windows, 0.0)
    assert state.slack[0] == pytest.approx(expected, abs=1e-3)


def test_slack_at_every_position_is_tight():
    """F_k must be exactly the largest delay the service start at k can absorb."""
    travel = [0, 100, 100, 100]
    service = [10, 10, 10, 0]
    windows = [UNBOUNDED, w(0, 5000), w(0, 900), w(0, 5000)]
    state = evaluate_sequence(travel, service, windows)
    assert state.feasible
    for k in range(1, len(travel)):
        slack = state.slack[k]
        at_limit = list(travel)
        at_limit[k] += slack
        assert reference_feasible(at_limit, service, windows, 0.0), f"slack[{k}] too small"
        over = list(travel)
        over[k] += slack + 1.0
        assert not reference_feasible(over, service, windows, 0.0), f"slack[{k}] too large"
    # Position 0 corresponds to delaying the departure itself.
    assert reference_feasible(travel, service, windows, state.slack[0])
    assert not reference_feasible(travel, service, windows, state.slack[0] + 1.0)


def test_can_delay_answers_the_o1_question():
    state = evaluate_sequence([0, 100], [0, 0], [UNBOUNDED, w(0, 400)])
    assert state.can_delay(0, 300)
    assert not state.can_delay(0, 301)
    assert state.can_delay(0, 0)


def test_can_delay_is_false_for_an_infeasible_route():
    state = evaluate_sequence([0, 500], [0, 0], [UNBOUNDED, w(0, 100)])
    assert not state.can_delay(0, 0.0)


def test_latest_feasible_start_equals_start_plus_slack():
    travel, service = [0, 100, 100], [0, 0, 0]
    windows = [UNBOUNDED, w(0, 600), w(0, 900)]
    latest = latest_feasible_start(travel, service, windows)
    assert latest == pytest.approx(reference_max_delay(travel, service, windows, 0.0), abs=1e-3)


def test_latest_feasible_start_is_none_when_infeasible():
    assert latest_feasible_start([0, 500], [0, 0], [UNBOUNDED, w(0, 10)]) is None


def test_waiting_downstream_absorbs_delay():
    """A long wait later in the route means an early delay costs nothing."""
    windows = [UNBOUNDED, w(1000, 1100), w(0, 1200)]
    state = evaluate_sequence([0, 10, 10], [0, 0, 0], windows)
    # Arrival at node 1 is at t=10 but service cannot start before 1000, so the
    # route can absorb ~1090s of delay even though node 1's window is narrow.
    assert state.slack[0] == pytest.approx(1090.0)


def test_concat_feasible_accepts_a_splice_inside_the_slack():
    prefix = evaluate_sequence([0, 100], [10, 10], [UNBOUNDED, UNBOUNDED])
    suffix = evaluate_sequence([0, 50], [0, 0], [w(0, 1000), w(0, 1000)])
    assert concat_feasible(prefix, 1, 10 + 5, suffix, 0)


def test_concat_feasible_rejects_a_splice_beyond_the_slack():
    prefix = evaluate_sequence([0, 100], [10, 10], [UNBOUNDED, UNBOUNDED])
    suffix = evaluate_sequence([0, 50], [0, 0], [w(0, 50), w(0, 100)])
    assert not concat_feasible(prefix, 1, 10 + 500, suffix, 0)


def test_concat_feasible_rejects_an_unreachable_link():
    prefix = evaluate_sequence([0], [0], [UNBOUNDED])
    suffix = evaluate_sequence([0], [0], [UNBOUNDED])
    assert not concat_feasible(prefix, 0, float("inf"), suffix, 0)


def test_concat_feasible_rejects_infeasible_operands():
    bad = evaluate_sequence([0, 500], [0, 0], [UNBOUNDED, w(0, 10)])
    good = evaluate_sequence([0], [0], [UNBOUNDED])
    assert not concat_feasible(bad, 0, 0.0, good, 0)
    assert not concat_feasible(good, 0, 0.0, bad, 0)
