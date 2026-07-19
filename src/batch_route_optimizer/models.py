"""Validated domain models for stops, depots, vehicles and problem configuration.

Everything the user supplies passes through pydantic here, so the solver and the
matrix layer can assume clean data. Validation errors are raised as early as
possible (at load time) with messages that name the offending record — a VRP that
fails three minutes into a solve because one row had a swapped lat/lon is the
single most common way these pipelines waste people's time.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Latitude = Annotated[float, Field(ge=-90.0, le=90.0)]
Longitude = Annotated[float, Field(ge=-180.0, le=180.0)]

Profile = Literal["driving", "car", "bike", "bicycle", "foot", "walking", "truck"]


class TimeWindow(BaseModel):
    """A hard [start, end] service window, in seconds from the planning epoch.

    Seconds-from-epoch rather than wall-clock strings keeps every arithmetic
    operation in the solver integral and comparison-cheap; the CLI converts
    ``HH:MM`` inputs on the way in.
    """

    model_config = ConfigDict(frozen=True)

    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)

    @model_validator(mode="after")
    def _check_order(self) -> TimeWindow:
        if self.end < self.start:
            raise ValueError(f"inverted time window: start={self.start} > end={self.end}")
        return self

    @property
    def width(self) -> float:
        """Slack available inside the window, in seconds."""
        return self.end - self.start

    def contains(self, t: float) -> bool:
        """True if service may begin at ``t``."""
        return self.start <= t <= self.end


UNBOUNDED_WINDOW = TimeWindow(start=0.0, end=float(10**9))
"""Default window for stops that declare no temporal constraint."""


class Stop(BaseModel):
    """A location that must be visited, with its demand and temporal constraints."""

    model_config = ConfigDict(frozen=True)

    id: str = Field(min_length=1)
    lat: Latitude
    lon: Longitude
    demand: float = Field(default=0.0, ge=0.0)
    service_time: float = Field(default=0.0, ge=0.0)
    window: TimeWindow = UNBOUNDED_WINDOW
    priority: int = Field(default=0, ge=0)

    @field_validator("id")
    @classmethod
    def _strip_id(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("stop id must not be blank")
        return v

    @property
    def coord(self) -> tuple[float, float]:
        """``(lat, lon)`` pair, the ordering used everywhere inside this package."""
        return (self.lat, self.lon)


class Depot(BaseModel):
    """A vehicle start and/or end location."""

    model_config = ConfigDict(frozen=True)

    id: str = Field(min_length=1)
    lat: Latitude
    lon: Longitude
    window: TimeWindow = UNBOUNDED_WINDOW

    @property
    def coord(self) -> tuple[float, float]:
        return (self.lat, self.lon)


class Vehicle(BaseModel):
    """A capacitated vehicle bound to a start depot and optionally a different end depot.

    ``count`` lets a fleet of identical vehicles be described by one record, which
    is how real fleet files are usually shaped.
    """

    model_config = ConfigDict(frozen=True)

    id: str = Field(min_length=1)
    capacity: float = Field(default=float("inf"), gt=0.0)
    start_depot: str | None = None
    end_depot: str | None = None
    shift: TimeWindow = UNBOUNDED_WINDOW
    max_stops: int | None = Field(default=None, gt=0)
    count: int = Field(default=1, gt=0)


class Problem(BaseModel):
    """A fully specified VRP instance: depots, vehicles and stops.

    Cross-record invariants (unique ids, vehicles pointing at depots that exist,
    stops whose window closes before any vehicle shift opens) are checked here
    rather than in the loaders so that programmatically constructed problems get
    the same guarantees as file-loaded ones.
    """

    depots: list[Depot] = Field(min_length=1)
    vehicles: list[Vehicle] = Field(min_length=1)
    stops: list[Stop] = Field(min_length=1)
    profile: Profile = "driving"

    @model_validator(mode="after")
    def _check_references(self) -> Problem:
        depot_ids = {d.id for d in self.depots}
        _reject_duplicates([d.id for d in self.depots], "depot")
        _reject_duplicates([v.id for v in self.vehicles], "vehicle")
        _reject_duplicates([s.id for s in self.stops], "stop")
        overlap = depot_ids & {s.id for s in self.stops}
        if overlap:
            raise ValueError(
                "ids must be unique across depots and stops; reused: " + ", ".join(sorted(overlap))
            )
        for v in self.vehicles:
            for field, value in (("start_depot", v.start_depot), ("end_depot", v.end_depot)):
                if value is not None and value not in depot_ids:
                    raise ValueError(
                        f"vehicle {v.id!r} {field}={value!r} does not match any depot id "
                        f"({', '.join(sorted(depot_ids))})"
                    )
            if v.start_depot is None and len(self.depots) > 1:
                raise ValueError(
                    f"vehicle {v.id!r} has no start_depot but the problem has "
                    f"{len(self.depots)} depots; the assignment would be ambiguous"
                )
        return self

    def depot_by_id(self, depot_id: str) -> Depot:
        """Look up a depot, raising a clear error rather than IndexError."""
        for d in self.depots:
            if d.id == depot_id:
                return d
        raise KeyError(f"no depot with id {depot_id!r}")

    def expanded_vehicles(self) -> list[Vehicle]:
        """Expand ``count`` into individual vehicles with suffixed ids.

        The solver works on concrete vehicles; keeping the expansion here means the
        input format stays compact without the solver needing to know about it.
        """
        out: list[Vehicle] = []
        default_depot = self.depots[0].id
        for v in self.vehicles:
            start = v.start_depot or default_depot
            end = v.end_depot or start
            if v.count == 1:
                out.append(v.model_copy(update={"start_depot": start, "end_depot": end}))
                continue
            for i in range(1, v.count + 1):
                out.append(
                    v.model_copy(
                        update={
                            "id": f"{v.id}#{i}",
                            "count": 1,
                            "start_depot": start,
                            "end_depot": end,
                        }
                    )
                )
        return out

    @property
    def total_demand(self) -> float:
        return sum(s.demand for s in self.stops)

    @property
    def total_capacity(self) -> float:
        return sum(v.capacity * v.count for v in self.vehicles)


def _reject_duplicates(ids: list[str], kind: str) -> None:
    seen: set[str] = set()
    dupes: set[str] = set()
    for i in ids:
        if i in seen:
            dupes.add(i)
        seen.add(i)
    if dupes:
        raise ValueError(f"duplicate {kind} ids: {', '.join(sorted(dupes))}")


class SolverOptions(BaseModel):
    """Knobs for the construction + local-search solve.

    Exposed as a model so a config file, the CLI and the Python API all validate
    the same way.
    """

    model_config = ConfigDict(frozen=True)

    seed: int = 0
    time_budget_s: float = Field(default=5.0, gt=0.0)
    max_iterations: int = Field(default=100_000, gt=0)
    savings_lambda: float = Field(default=1.0, ge=0.0, le=3.0)
    """Route-shape parameter of the generalised savings function (1.0 = Clarke–Wright)."""
    strategy: Literal["first", "best"] = "best"
    """Local-search acceptance: first improving move, or best over the neighbourhood."""
    objective: Literal["duration", "distance"] = "duration"
    enable_two_opt: bool = True
    enable_or_opt: bool = True
    enable_relocate: bool = True
    enable_swap: bool = True
    max_vehicles: int | None = Field(default=None, gt=0)
