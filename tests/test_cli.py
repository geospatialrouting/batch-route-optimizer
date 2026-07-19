"""CLI tests. Every invocation uses the offline `fake` engine — no network."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from batch_route_optimizer.cli import main

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
STOPS = str(EXAMPLES / "stops.csv")
DEPOTS = str(EXAMPLES / "depots.csv")
FLEET = str(EXAMPLES / "fleet.csv")

OFFLINE = ["--engine", "fake", "--no-cache"]


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


def test_help_lists_every_command(runner):
    result = runner.invoke(main, ["--help"])
    assert result.exit_code == 0
    for command in ("solve", "matrix", "validate", "report"):
        assert command in result.output


def test_validate_accepts_the_bundled_example(runner):
    result = runner.invoke(
        main, ["validate", "--stops", STOPS, "--depots", DEPOTS, "--vehicles", FLEET]
    )
    assert result.exit_code == 0
    assert "inputs are valid" in result.output


def test_validate_warns_when_demand_exceeds_capacity(runner, tmp_path):
    stops = tmp_path / "s.csv"
    stops.write_text("id,lat,lon,demand\ns1,52.5,13.4,500\n", encoding="utf-8")
    depots = tmp_path / "d.csv"
    depots.write_text("id,lat,lon\nD,52.51,13.41\n", encoding="utf-8")
    fleet = tmp_path / "f.csv"
    fleet.write_text("id,capacity,depot\nv,10,D\n", encoding="utf-8")
    result = runner.invoke(
        main, ["validate", "--stops", str(stops), "--depots", str(depots), "--vehicles", str(fleet)]
    )
    assert result.exit_code == 1
    assert "exceeds total fleet capacity" in result.output


def test_validate_reports_loader_errors_and_exits_two(runner, tmp_path):
    stops = tmp_path / "s.csv"
    stops.write_text("id,lat,lon\nbad,999,0\n", encoding="utf-8")
    result = runner.invoke(main, ["validate", "--stops", str(stops)])
    assert result.exit_code == 2


def test_solve_runs_offline_and_serves_every_stop(runner):
    result = runner.invoke(
        main,
        [
            "solve",
            "--stops",
            STOPS,
            "--depots",
            DEPOTS,
            "--vehicles",
            FLEET,
            *OFFLINE,
            "--time-budget",
            "1",
            "--quiet",
        ],
    )
    assert result.exit_code == 0
    assert "unassigned=0" in result.output
    assert "stops_served=25" in result.output


def test_solve_is_deterministic_across_runs(runner):
    args = [
        "solve",
        "--stops",
        STOPS,
        "--depots",
        DEPOTS,
        "--vehicles",
        FLEET,
        *OFFLINE,
        "--time-budget",
        "1",
        "--seed",
        "5",
        "--quiet",
    ]
    first = runner.invoke(main, args)
    second = runner.invoke(main, args)
    assert first.output.splitlines()[0] == second.output.splitlines()[0]


def test_solve_writes_all_three_export_formats(runner, tmp_path):
    out = tmp_path / "out"
    result = runner.invoke(
        main,
        [
            "solve",
            "--stops",
            STOPS,
            "--depots",
            DEPOTS,
            "--vehicles",
            FLEET,
            *OFFLINE,
            "--time-budget",
            "1",
            "--out",
            str(out),
            "--quiet",
        ],
    )
    assert result.exit_code == 0
    assert (out / "solution.csv").exists()
    payload = json.loads((out / "solution.json").read_text())
    assert payload["summary"]["stops_served"] == 25
    fc = json.loads((out / "solution.geojson").read_text())
    assert fc["type"] == "FeatureCollection"
    assert any(f["geometry"]["type"] == "LineString" for f in fc["features"])


def test_solve_exits_three_when_stops_are_unassigned(runner, tmp_path):
    stops = tmp_path / "s.csv"
    stops.write_text("id,lat,lon,demand\ns1,52.50,13.40,1\ns2,52.51,13.41,999\n", encoding="utf-8")
    depots = tmp_path / "d.csv"
    depots.write_text("id,lat,lon\nD,52.52,13.42\n", encoding="utf-8")
    fleet = tmp_path / "f.csv"
    fleet.write_text("id,capacity,depot\nv,10,D\n", encoding="utf-8")
    result = runner.invoke(
        main,
        [
            "solve",
            "--stops",
            str(stops),
            "--depots",
            str(depots),
            "--vehicles",
            str(fleet),
            *OFFLINE,
            "--time-budget",
            "0.5",
            "--quiet",
        ],
    )
    assert result.exit_code == 3
    assert "capacity" in result.output


def test_matrix_dry_run_reports_the_request_plan(runner):
    result = runner.invoke(
        main, ["matrix", "--stops", STOPS, *OFFLINE, "--max-table-coordinates", "20", "--dry-run"]
    )
    assert result.exit_code == 0
    assert "625 cells" in result.output
    assert "9 request(s)" in result.output


def test_matrix_long_format_has_a_row_per_pair(runner, tmp_path):
    out = tmp_path / "m.csv"
    result = runner.invoke(
        main, ["matrix", "--stops", STOPS, *OFFLINE, "--format", "long", "--out", str(out)]
    )
    assert result.exit_code == 0
    lines = out.read_text().strip().splitlines()
    assert len(lines) == 25 * 25 + 1


def test_matrix_wide_format_is_square(runner, tmp_path):
    out = tmp_path / "m.csv"
    runner.invoke(
        main, ["matrix", "--stops", STOPS, *OFFLINE, "--format", "wide", "--out", str(out)]
    )
    lines = out.read_text().strip().splitlines()
    assert len(lines) == 26
    assert lines[0].startswith("from_id,s01,")


def test_matrix_json_format_round_trips(runner, tmp_path):
    out = tmp_path / "m.json"
    runner.invoke(
        main, ["matrix", "--stops", STOPS, *OFFLINE, "--format", "json", "--out", str(out)]
    )
    payload = json.loads(out.read_text())
    assert len(payload["ids"]) == 25
    assert len(payload["durations"]) == 25


def test_matrix_many_to_many_mode(runner, tmp_path):
    sources = tmp_path / "src.csv"
    sources.write_text("id,lat,lon\na1,52.50,13.40\na2,52.51,13.41\n", encoding="utf-8")
    targets = tmp_path / "tgt.csv"
    targets.write_text(
        "id,lat,lon\nb1,52.52,13.42\nb2,52.53,13.43\nb3,52.54,13.44\n", encoding="utf-8"
    )
    result = runner.invoke(
        main,
        [
            "matrix",
            "--sources",
            str(sources),
            "--targets",
            str(targets),
            *OFFLINE,
            "--format",
            "long",
        ],
    )
    assert result.exit_code == 0
    assert len(result.output.strip().splitlines()) == 2 * 3 + 1


def test_matrix_requires_stops_or_a_source_target_pair(runner):
    result = runner.invoke(main, ["matrix", *OFFLINE])
    assert result.exit_code == 2
    assert "--sources" in result.output


def test_matrix_cache_makes_the_second_run_free(runner, tmp_path):
    cache = tmp_path / "cache"
    args = [
        "matrix",
        "--stops",
        STOPS,
        "--engine",
        "fake",
        "--cache-dir",
        str(cache),
        "--max-table-coordinates",
        "20",
        "--format",
        "wide",
        "--out",
        str(tmp_path / "m.csv"),
    ]
    first = runner.invoke(main, args)
    assert first.exit_code == 0
    assert "9 fetched" in first.output.replace("\n", "")
    second = runner.invoke(main, args)
    assert "0 fetched, 9 cached" in second.output.replace("\n", "")


def test_report_rerenders_a_saved_solution(runner, tmp_path):
    out = tmp_path / "out"
    runner.invoke(
        main,
        [
            "solve",
            "--stops",
            STOPS,
            "--depots",
            DEPOTS,
            "--vehicles",
            FLEET,
            *OFFLINE,
            "--time-budget",
            "1",
            "--out",
            str(out),
            "--quiet",
        ],
    )
    result = runner.invoke(main, ["report", str(out / "solution.json"), "--show-sequences"])
    assert result.exit_code == 0
    assert "Solution summary" in result.output
    assert "Routes" in result.output


def test_report_rejects_a_file_that_is_not_a_solution(runner, tmp_path):
    path = tmp_path / "x.json"
    path.write_text('{"hello": 1}', encoding="utf-8")
    result = runner.invoke(main, ["report", str(path)])
    assert result.exit_code == 2


def test_report_rejects_invalid_json(runner, tmp_path):
    path = tmp_path / "x.json"
    path.write_text("{not json", encoding="utf-8")
    result = runner.invoke(main, ["report", str(path)])
    assert result.exit_code == 2
    assert "not valid JSON" in result.output


def test_solve_rejects_an_unknown_engine(runner):
    result = runner.invoke(main, ["solve", "--stops", STOPS, "--engine", "graphhopper"])
    assert result.exit_code != 0
