"""Reading stops, depots, fleets and whole problems from CSV, JSON and GeoJSON.

Loader errors are the ones users hit most, so every failure here names the file,
the row (1-based, counting the header the way a spreadsheet does) and the field.
``LoadError`` collects *all* the problems in a file rather than stopping at the
first, because fixing a 500-row stop list one error per run is miserable.
"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from .models import Depot, Problem, Stop, TimeWindow, Vehicle

_TIME_RE = re.compile(r"^(\d{1,3}):([0-5]\d)(?::([0-5]\d))?$")

_STOP_ALIASES = {
    "id": "id",
    "stop_id": "id",
    "name": "id",
    "lat": "lat",
    "latitude": "lat",
    "y": "lat",
    "lon": "lon",
    "lng": "lon",
    "long": "lon",
    "longitude": "lon",
    "x": "lon",
    "demand": "demand",
    "quantity": "demand",
    "qty": "demand",
    "weight": "demand",
    "service_time": "service_time",
    "service": "service_time",
    "dwell": "service_time",
    "tw_start": "tw_start",
    "window_start": "tw_start",
    "ready_time": "tw_start",
    "earliest": "tw_start",
    "open": "tw_start",
    "tw_end": "tw_end",
    "window_end": "tw_end",
    "due_time": "tw_end",
    "latest": "tw_end",
    "close": "tw_end",
    "priority": "priority",
}


@dataclass(eq=False)
class LoadError(ValueError):
    """Aggregated validation failures for one input file."""

    path: str
    problems: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        head = f"{len(self.problems)} problem(s) in {self.path}:"
        return "\n".join([head, *(f"  - {p}" for p in self.problems)])


def parse_time(value: Any, *, field_name: str = "time") -> float:
    """Parse seconds, ``HH:MM`` or ``HH:MM:SS`` into seconds from the planning epoch.

    Hours above 24 are allowed (``26:00`` = 2am the next day), which is how overnight
    shifts are normally written in fleet exports.
    """
    if value is None or value == "":
        raise ValueError(f"{field_name} is empty")
    if isinstance(value, int | float):
        seconds = float(value)
    else:
        text = str(value).strip()
        match = _TIME_RE.match(text)
        if match:
            h, m, s = match.group(1), match.group(2), match.group(3) or "0"
            seconds = int(h) * 3600 + int(m) * 60 + int(s)
        else:
            try:
                seconds = float(text)
            except ValueError:
                raise ValueError(f"{field_name}={value!r} is not seconds or HH:MM[:SS]") from None
    if seconds < 0:
        raise ValueError(f"{field_name}={value!r} is negative")
    return seconds


def format_time(seconds: float) -> str:
    """Inverse of :func:`parse_time` for the ``HH:MM:SS`` used in exports."""
    total = int(round(seconds))
    return f"{total // 3600:02d}:{(total % 3600) // 60:02d}:{total % 60:02d}"


def _window_from(row: dict[str, Any]) -> TimeWindow | None:
    start = row.get("tw_start")
    end = row.get("tw_end")
    if start in (None, "") and end in (None, ""):
        return None
    lo = parse_time(start, field_name="tw_start") if start not in (None, "") else 0.0
    hi = parse_time(end, field_name="tw_end") if end not in (None, "") else float(10**9)
    return TimeWindow(start=lo, end=hi)


def _normalise_keys(row: dict[str, Any]) -> dict[str, Any]:
    """Map common column spellings onto canonical field names.

    Fleet exports never agree on whether it is ``lng`` or ``lon``, ``due_time`` or
    ``tw_end``. Accepting the usual synonyms removes a whole class of support
    questions; unknown columns are passed through untouched and ignored.
    """
    out: dict[str, Any] = {}
    for key, value in row.items():
        if key is None:
            continue
        canonical = _STOP_ALIASES.get(key.strip().lower(), key.strip())
        out[canonical] = value
    return out


def _read_rows(path: Path) -> tuple[list[dict[str, Any]], str]:
    """Read a CSV, JSON or GeoJSON file into a list of flat dicts."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        with path.open(newline="", encoding="utf-8-sig") as fh:
            return ([dict(r) for r in csv.DictReader(fh)], "csv")
    if suffix in (".json", ".geojson"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and payload.get("type") == "FeatureCollection":
            return (_geojson_rows(payload), "geojson")
        if isinstance(payload, list):
            return (payload, "json")
        if isinstance(payload, dict):
            for key in ("stops", "depots", "vehicles", "features", "items"):
                if key in payload and isinstance(payload[key], list):
                    return (payload[key], "json")
        raise ValueError(
            f"{path} is JSON but not a list, a FeatureCollection, or an object with a "
            "'stops'/'depots'/'vehicles' array"
        )
    raise ValueError(f"unsupported file type {suffix!r} for {path}; use .csv, .json or .geojson")


def _geojson_rows(payload: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for i, feature in enumerate(payload.get("features") or []):
        geometry = feature.get("geometry") or {}
        if geometry.get("type") != "Point":
            raise ValueError(
                f"feature {i} has geometry type {geometry.get('type')!r}; only Point is "
                "supported for stops and depots"
            )
        coords = geometry.get("coordinates") or []
        if len(coords) < 2:
            raise ValueError(f"feature {i} has no usable coordinates")
        row = dict(feature.get("properties") or {})
        row.setdefault("id", feature.get("id"))
        row["lon"], row["lat"] = float(coords[0]), float(coords[1])
        rows.append(row)
    return rows


def _coerce_float(value: Any, field_name: str) -> float:
    if value in (None, ""):
        raise ValueError(f"{field_name} is empty")
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{field_name}={value!r} is not a number") from None


def load_stops(path: str | Path) -> list[Stop]:
    """Load stops from CSV, JSON or GeoJSON, reporting every bad row at once."""
    path = Path(path)
    rows, _ = _read_rows(path)
    if not rows:
        raise LoadError(str(path), ["file contains no records"])
    stops: list[Stop] = []
    problems: list[str] = []
    seen: dict[str, int] = {}
    for n, raw in enumerate(rows, start=2):
        row = _normalise_keys(raw)
        try:
            stop_id = str(row.get("id") or "").strip()
            if not stop_id:
                raise ValueError("id is empty")
            if stop_id in seen:
                raise ValueError(f"duplicate id {stop_id!r} (first seen on row {seen[stop_id]})")
            window = _window_from(row)
            stop = Stop(
                id=stop_id,
                lat=_coerce_float(row.get("lat"), "lat"),
                lon=_coerce_float(row.get("lon"), "lon"),
                demand=float(row.get("demand") or 0.0),
                service_time=parse_time(row.get("service_time") or 0, field_name="service_time"),
                **({"window": window} if window else {}),
                priority=int(row.get("priority") or 0),
            )
        except (ValueError, TypeError) as exc:
            problems.append(f"row {n}: {exc}")
            continue
        except ValidationError as exc:
            problems.append(f"row {n}: {_first_pydantic_message(exc)}")
            continue
        seen[stop_id] = n
        stops.append(stop)
    if problems:
        raise LoadError(str(path), problems)
    return stops


def load_depots(path: str | Path) -> list[Depot]:
    """Load depots. Same formats and diagnostics as :func:`load_stops`."""
    path = Path(path)
    rows, _ = _read_rows(path)
    depots: list[Depot] = []
    problems: list[str] = []
    for n, raw in enumerate(rows, start=2):
        row = _normalise_keys(raw)
        try:
            window = _window_from(row)
            depots.append(
                Depot(
                    id=str(row.get("id") or "").strip(),
                    lat=_coerce_float(row.get("lat"), "lat"),
                    lon=_coerce_float(row.get("lon"), "lon"),
                    **({"window": window} if window else {}),
                )
            )
        except (ValueError, TypeError) as exc:
            problems.append(f"row {n}: {exc}")
        except ValidationError as exc:
            problems.append(f"row {n}: {_first_pydantic_message(exc)}")
    if problems:
        raise LoadError(str(path), problems)
    if not depots:
        raise LoadError(str(path), ["no depots found"])
    return depots


def load_vehicles(path: str | Path) -> list[Vehicle]:
    """Load a fleet definition (CSV or JSON)."""
    path = Path(path)
    rows, _ = _read_rows(path)
    vehicles: list[Vehicle] = []
    problems: list[str] = []
    for n, raw in enumerate(rows, start=2):
        row = {(k.strip().lower() if isinstance(k, str) else k): v for k, v in raw.items()}
        try:
            shift = None
            if row.get("shift_start") not in (None, "") or row.get("shift_end") not in (None, ""):
                shift = TimeWindow(
                    start=parse_time(row.get("shift_start") or 0, field_name="shift_start"),
                    end=parse_time(row.get("shift_end") or 10**9, field_name="shift_end"),
                )
            capacity = row.get("capacity")
            vehicles.append(
                Vehicle(
                    id=str(row.get("id") or "").strip(),
                    capacity=float(capacity) if capacity not in (None, "") else float("inf"),
                    start_depot=(row.get("start_depot") or row.get("depot") or None) or None,
                    end_depot=(row.get("end_depot") or None) or None,
                    max_stops=(
                        int(row["max_stops"]) if row.get("max_stops") not in (None, "") else None
                    ),
                    count=int(row.get("count") or 1),
                    **({"shift": shift} if shift else {}),
                )
            )
        except (ValueError, TypeError) as exc:
            problems.append(f"row {n}: {exc}")
        except ValidationError as exc:
            problems.append(f"row {n}: {_first_pydantic_message(exc)}")
    if problems:
        raise LoadError(str(path), problems)
    if not vehicles:
        raise LoadError(str(path), ["no vehicles found"])
    return vehicles


def load_problem(
    *,
    stops: str | Path,
    depots: str | Path | None = None,
    vehicles: str | Path | None = None,
    profile: str = "driving",
) -> Problem:
    """Assemble a :class:`Problem` from separate stop/depot/fleet files.

    When ``depots`` is omitted, any record in the stops file flagged
    ``type=depot`` is promoted to a depot — a convenience for the common case of a
    single spreadsheet holding the whole job.
    """
    stop_path = Path(stops)
    all_stops = load_stops(stop_path)
    depot_records: list[Depot]
    if depots is not None:
        depot_records = load_depots(depots)
    else:
        rows, _ = _read_rows(stop_path)
        flagged = {
            str(_normalise_keys(r).get("id", "")).strip()
            for r in rows
            if str(_normalise_keys(r).get("type", "")).strip().lower() == "depot"
        }
        if not flagged:
            raise LoadError(
                str(stop_path),
                [
                    "no depot file given and no row has type=depot; "
                    "supply --depots or mark a row with type=depot"
                ],
            )
        depot_records = [
            Depot(id=s.id, lat=s.lat, lon=s.lon, window=s.window)
            for s in all_stops
            if s.id in flagged
        ]
        all_stops = [s for s in all_stops if s.id not in flagged]

    fleet = (
        load_vehicles(vehicles)
        if vehicles is not None
        else [Vehicle(id="vehicle", start_depot=depot_records[0].id)]
    )
    try:
        return Problem(depots=depot_records, vehicles=fleet, stops=all_stops, profile=profile)  # type: ignore[arg-type]
    except ValidationError as exc:
        raise LoadError(str(stop_path), [_first_pydantic_message(exc)]) from exc


def _first_pydantic_message(exc: ValidationError) -> str:
    """Flatten a pydantic error into one readable line."""
    parts = []
    for err in exc.errors():
        loc = ".".join(str(x) for x in err["loc"]) or "<record>"
        parts.append(f"{loc}: {err['msg']}")
    return "; ".join(parts)
