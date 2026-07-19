from __future__ import annotations

import pytest
from pydantic import ValidationError

from batch_route_optimizer.models import Depot, Problem, Stop, TimeWindow, Vehicle


def test_time_window_rejects_inverted_bounds():
    with pytest.raises(ValidationError, match="inverted time window"):
        TimeWindow(start=600.0, end=300.0)


def test_time_window_zero_width_is_allowed():
    tw = TimeWindow(start=600.0, end=600.0)
    assert tw.width == 0.0
    assert tw.contains(600.0)
    assert not tw.contains(600.1)


@pytest.mark.parametrize(
    ("lat", "lon"),
    [(91.0, 0.0), (-91.0, 0.0), (0.0, 181.0), (0.0, -181.0)],
)
def test_stop_rejects_out_of_range_coordinates(lat, lon):
    with pytest.raises(ValidationError):
        Stop(id="s", lat=lat, lon=lon)


def test_stop_rejects_blank_id():
    with pytest.raises(ValidationError):
        Stop(id="   ", lat=0.0, lon=0.0)


def test_stop_rejects_negative_demand():
    with pytest.raises(ValidationError):
        Stop(id="s", lat=0.0, lon=0.0, demand=-1.0)


def test_problem_rejects_duplicate_stop_ids():
    with pytest.raises(ValidationError, match="duplicate stop ids: dup"):
        Problem(
            depots=[Depot(id="D", lat=0, lon=0)],
            vehicles=[Vehicle(id="v")],
            stops=[Stop(id="dup", lat=1, lon=1), Stop(id="dup", lat=2, lon=2)],
        )


def test_problem_rejects_id_shared_between_depot_and_stop():
    with pytest.raises(ValidationError, match="reused: X"):
        Problem(
            depots=[Depot(id="X", lat=0, lon=0)],
            vehicles=[Vehicle(id="v")],
            stops=[Stop(id="X", lat=1, lon=1)],
        )


def test_problem_rejects_vehicle_pointing_at_unknown_depot():
    with pytest.raises(ValidationError, match="does not match any depot id"):
        Problem(
            depots=[Depot(id="D", lat=0, lon=0)],
            vehicles=[Vehicle(id="v", start_depot="nope")],
            stops=[Stop(id="s", lat=1, lon=1)],
        )


def test_problem_requires_explicit_depot_when_multi_depot():
    with pytest.raises(ValidationError, match="ambiguous"):
        Problem(
            depots=[Depot(id="D1", lat=0, lon=0), Depot(id="D2", lat=1, lon=1)],
            vehicles=[Vehicle(id="v")],
            stops=[Stop(id="s", lat=1, lon=1)],
        )


def test_expanded_vehicles_suffixes_ids_and_fills_depots():
    problem = Problem(
        depots=[Depot(id="D", lat=0, lon=0)],
        vehicles=[Vehicle(id="van", capacity=10.0, count=3)],
        stops=[Stop(id="s", lat=1, lon=1)],
    )
    expanded = problem.expanded_vehicles()
    assert [v.id for v in expanded] == ["van#1", "van#2", "van#3"]
    assert all(v.start_depot == "D" and v.end_depot == "D" for v in expanded)
    assert all(v.count == 1 for v in expanded)


def test_expanded_vehicles_keeps_single_vehicle_id_unchanged():
    problem = Problem(
        depots=[Depot(id="D", lat=0, lon=0)],
        vehicles=[Vehicle(id="van", capacity=10.0)],
        stops=[Stop(id="s", lat=1, lon=1)],
    )
    assert [v.id for v in problem.expanded_vehicles()] == ["van"]


def test_total_capacity_accounts_for_count():
    problem = Problem(
        depots=[Depot(id="D", lat=0, lon=0)],
        vehicles=[Vehicle(id="van", capacity=10.0, count=4)],
        stops=[Stop(id="s", lat=1, lon=1, demand=5.0)],
    )
    assert problem.total_capacity == 40.0
    assert problem.total_demand == 5.0


def test_depot_by_id_raises_a_useful_key_error():
    problem = Problem(
        depots=[Depot(id="D", lat=0, lon=0)],
        vehicles=[Vehicle(id="v")],
        stops=[Stop(id="s", lat=1, lon=1)],
    )
    with pytest.raises(KeyError, match="no depot with id 'zzz'"):
        problem.depot_by_id("zzz")
