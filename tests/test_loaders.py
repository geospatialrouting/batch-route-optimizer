from __future__ import annotations

import json

import pytest

from batch_route_optimizer.loaders import (
    LoadError,
    format_time,
    load_depots,
    load_problem,
    load_stops,
    load_vehicles,
    parse_time,
)

GOOD_CSV = """id,lat,lon,demand,service_time,tw_start,tw_end
s1,52.52,13.40,10,00:05,08:00,12:00
s2,52.50,13.42,5,300,09:00,13:00
"""


def write(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0, 0.0),
        ("0", 0.0),
        ("08:30", 30600.0),
        ("08:30:15", 30615.0),
        ("26:00", 93600.0),
        (90.5, 90.5),
    ],
)
def test_parse_time_accepts_seconds_and_clock_strings(value, expected):
    assert parse_time(value) == expected


@pytest.mark.parametrize("value", ["8:70", "not-a-time", "", None, "-5"])
def test_parse_time_rejects_nonsense(value):
    with pytest.raises(ValueError):
        parse_time(value, field_name="tw_start")


def test_format_time_round_trips():
    assert format_time(parse_time("07:45:30")) == "07:45:30"


def test_load_stops_csv_parses_windows_and_service_time(tmp_path):
    stops = load_stops(write(tmp_path, "s.csv", GOOD_CSV))
    assert [s.id for s in stops] == ["s1", "s2"]
    assert stops[0].service_time == 300.0
    assert stops[0].window.start == 8 * 3600
    assert stops[1].service_time == 300.0


def test_load_stops_accepts_column_aliases(tmp_path):
    text = "stop_id,latitude,lng,qty\nx,1.0,2.0,4\n"
    stops = load_stops(write(tmp_path, "s.csv", text))
    assert stops[0].id == "x"
    assert (stops[0].lat, stops[0].lon, stops[0].demand) == (1.0, 2.0, 4.0)


def test_load_stops_reports_every_bad_row_at_once(tmp_path):
    text = "id,lat,lon\ngood,1,2\nbad1,999,2\n,3,4\nbad3,x,4\n"
    with pytest.raises(LoadError) as exc:
        load_stops(write(tmp_path, "s.csv", text))
    message = str(exc.value)
    assert "row 3" in message and "row 4" in message and "row 5" in message
    assert message.count("- ") == 3


def test_load_stops_rejects_duplicate_ids_with_first_row_reference(tmp_path):
    text = "id,lat,lon\ndup,1,2\ndup,3,4\n"
    with pytest.raises(LoadError, match=r"duplicate id 'dup' \(first seen on row 2\)"):
        load_stops(write(tmp_path, "s.csv", text))


def test_load_stops_rejects_inverted_time_window(tmp_path):
    text = "id,lat,lon,tw_start,tw_end\ns1,1,2,12:00,08:00\n"
    with pytest.raises(LoadError, match="inverted time window"):
        load_stops(write(tmp_path, "s.csv", text))


def test_load_stops_rejects_empty_file(tmp_path):
    with pytest.raises(LoadError, match="no records"):
        load_stops(write(tmp_path, "s.csv", "id,lat,lon\n"))


def test_load_stops_from_geojson(tmp_path):
    payload = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [13.4, 52.5]},
                "properties": {"id": "g1", "demand": 3},
            }
        ],
    }
    stops = load_stops(write(tmp_path, "s.geojson", json.dumps(payload)))
    assert stops[0].id == "g1"
    assert (stops[0].lat, stops[0].lon) == (52.5, 13.4)


def test_load_stops_rejects_non_point_geojson(tmp_path):
    payload = {
        "type": "FeatureCollection",
        "features": [{"type": "Feature", "geometry": {"type": "LineString", "coordinates": []}}],
    }
    with pytest.raises(ValueError, match="only Point is supported"):
        load_stops(write(tmp_path, "s.geojson", json.dumps(payload)))


def test_load_stops_from_json_array(tmp_path):
    payload = [{"id": "j1", "lat": 1.0, "lon": 2.0, "demand": 7}]
    stops = load_stops(write(tmp_path, "s.json", json.dumps(payload)))
    assert stops[0].demand == 7.0


def test_load_stops_rejects_unknown_extension(tmp_path):
    with pytest.raises(ValueError, match="unsupported file type"):
        load_stops(write(tmp_path, "s.txt", "whatever"))


def test_load_vehicles_defaults_to_infinite_capacity(tmp_path):
    vehicles = load_vehicles(write(tmp_path, "f.csv", "id,depot\nv1,D\n"))
    assert vehicles[0].capacity == float("inf")
    assert vehicles[0].start_depot == "D"


def test_load_vehicles_parses_shift_and_count(tmp_path):
    text = "id,capacity,depot,shift_start,shift_end,count,max_stops\nv,50,D,07:00,15:00,2,9\n"
    v = load_vehicles(write(tmp_path, "f.csv", text))[0]
    assert v.shift.start == 7 * 3600
    assert v.shift.end == 15 * 3600
    assert v.count == 2
    assert v.max_stops == 9


def test_load_depots_requires_at_least_one(tmp_path):
    with pytest.raises(LoadError, match="no depots found"):
        load_depots(write(tmp_path, "d.csv", "id,lat,lon\n"))


def test_load_problem_promotes_type_depot_rows(tmp_path):
    text = "id,lat,lon,type\nD,0,0,depot\ns1,1,1,stop\ns2,2,2,\n"
    problem = load_problem(stops=write(tmp_path, "s.csv", text))
    assert [d.id for d in problem.depots] == ["D"]
    assert [s.id for s in problem.stops] == ["s1", "s2"]


def test_load_problem_without_depots_or_flag_fails_clearly(tmp_path):
    with pytest.raises(LoadError, match="type=depot"):
        load_problem(stops=write(tmp_path, "s.csv", GOOD_CSV))


def test_load_problem_combines_separate_files(tmp_path):
    stops = write(tmp_path, "s.csv", GOOD_CSV)
    depots = write(tmp_path, "d.csv", "id,lat,lon\nD,52.51,13.41\n")
    fleet = write(tmp_path, "f.csv", "id,capacity,depot\nv1,100,D\n")
    problem = load_problem(stops=stops, depots=depots, vehicles=fleet)
    assert len(problem.stops) == 2
    assert problem.vehicles[0].capacity == 100.0
