# batch-route-optimizer

Batch routing and vehicle-routing-problem solving on top of a **local OSRM or
Valhalla** instance: chunked parallel distance matrices, vehicle capacities, time
windows, multiple depots, and CSV / JSON / GeoJSON export — with an explanation
for every stop that could not be served.

[![CI](https://github.com/geospatialrouting/batch-route-optimizer/actions/workflows/ci.yml/badge.svg)](https://github.com/geospatialrouting/batch-route-optimizer/actions/workflows/ci.yml)

---

## The problem it solves

You have a routing engine running locally and a spreadsheet of stops. Between
those two things sits a surprising amount of work:

1. **The matrix is too big for one request.** A stock `osrm-routed` caps `/table`
   at 100 coordinates, Valhalla's `max_matrix_locations` is typically 50. A
   300-stop job is 90,000 cells. You need to tile it into blocks that respect the
   limit — and an `n × n` block costs `2n` coordinates, not `n`, which is the
   single most common way people get a wall of HTTP 400s.
2. **Serial requests are unusably slow, unbounded parallel requests kill the
   server.** You want bounded concurrency, retries with jitter on the 502s that a
   container restart produces, and a cache so re-running the job after tweaking a
   constraint does not re-fetch everything.
3. **Then you still have to solve the VRP** — capacities, time windows, multiple
   depots, shifts — without pulling in a heavyweight solver.
4. **And when stops get dropped, you need to know why.** "17 unassigned" is not
   actionable. "s12 could not be served: window closes at 11:00, earliest arrival
   11:24" is.

This tool does all four, in pure Python, with a test suite that never touches the
network.

## How it works

```
stops.csv ─┐
depots.csv ├─► load + validate ─► matrix build ─► solve ─► report ─► export
fleet.csv ─┘   (pydantic)          (chunked,      (savings +          (csv/json/
                                    async,         local search)       geojson)
                                    cached)
```

Three layers, deliberately kept apart:

| Layer | Module | Knows about |
| --- | --- | --- |
| Transport | `clients/` | HTTP, engine dialects. One narrow interface: `table()` and `route_geometry()`. |
| Matrix | `matrix.py`, `cache.py` | Chunking, concurrency, retries, caching. Produces a dense `Matrix`. |
| Solver | `solver/` | Routes, constraints, cost. Takes a `Matrix`. **No HTTP anywhere.** |

That separation is why `FakeClient` (deterministic, haversine-based) can stand in
for a real engine across the entire test suite, and why the solver can be tested
against hand-built matrices with known optimal answers.

### Matrix building

`MatrixBuilder` plans the tiling with `plan_blocks()`, derives the block side from
the engine's coordinate limit (`limit // 2`, because sources and targets share one
coordinate list on OSRM), and issues the blocks concurrently with `asyncio` +
`httpx` behind a semaphore. Each block is retried on 5xx / timeout with
exponential backoff and full jitter, and cached on disk under a SHA-256 of the
exact coordinate block plus the profile. Unreachable pairs come back as `None`
from the engine and are stored as `inf`, so "no route" stays distinguishable from
"very far away" — a distinction the unassigned-reason classifier depends on.

### Solving

- **Construction:** parallel Clarke–Wright savings. Every merge is checked for
  capacity, time-window, shift and stop-count feasibility before it is applied.
  `--savings-lambda` is the generalised route-shape parameter (`1.0` is textbook
  Clarke–Wright; higher values penalise long inter-stop hops and produce rounder
  routes).
- **Improvement:** 2-opt, Or-opt (segments of 1–3, both orientations), inter-route
  relocate and inter-route swap. Every candidate's cost delta is computed in O(1)
  from arc costs; the expensive feasibility check only runs on candidates that
  actually improve. Only strictly improving moves are accepted, so the objective
  is monotonically non-increasing — a property the test suite asserts per operator.
- **Time windows:** feasibility uses Savelsbergh's **forward time slack**. One
  forward and one backward pass build arrays that answer "can this route absorb a
  delay of δ at position k?" in O(1), instead of re-simulating the route for every
  candidate move. The test suite checks the slack values against a deliberately
  naive reference simulator, position by position, for tightness in both
  directions.
- **Multi-depot** problems are decomposed by nearest-depot assignment, then solved
  per territory.
- **Determinism:** everything random is seeded. `--seed` reproduces a run exactly.

### 2-opt on asymmetric matrices

Textbook 2-opt assumes a symmetric cost matrix, so reversing a segment only
changes the two cut arcs. Real OSRM and Valhalla matrices are *not* symmetric —
one-way streets and turn restrictions see to that — so this implementation
computes the reversed segment's internal cost as well. Skipping that silently
accepts worsening moves on exactly the road networks you care about.

## Install (from a clone)

This project is not published to PyPI. Clone and install locally:

```bash
git clone https://github.com/geospatialrouting/batch-route-optimizer.git
cd batch-route-optimizer
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e .                   # add "[dev]" for the test/lint tooling
```

Python 3.11, 3.12 and 3.13 are supported and tested. Dependencies are
`httpx`, `click`, `rich` and `pydantic` — all pure Python, no geospatial binaries.

Run it either way:

```bash
batch-route-optimizer --help       # console script (also aliased as: bro)
python -m batch_route_optimizer --help
```

You do **not** need a routing engine to try it: `--engine fake` computes
haversine-based estimates offline, which is enough to check that your files,
constraints and flags all line up.

## Worked example

The repository ships a 25-stop, 2-depot, 5-van instance in `examples/`.

### 1. Validate the inputs first

```console
$ python -m batch_route_optimizer validate \
    --stops examples/stops.csv \
    --depots examples/depots.csv \
    --vehicles examples/fleet.csv

      Input summary
 Depots                 2
 Vehicles (expanded)    5
 Stops                 25
 Total demand         291
 Total capacity       600
 Matrix nodes          27

inputs are valid
```

This contacts nothing. It catches bad coordinates, duplicate ids, inverted time
windows, demand that exceeds the whole fleet, and stops whose window closes before
any shift opens.

### 2. Check what the matrix will cost before you build it

```console
$ python -m batch_route_optimizer matrix --stops examples/stops.csv --engine osrm --dry-run
25x25 = 625 cells; engine limit 100 coordinates/request -> block side 50 (using 50);
1 request(s) at concurrency 8
```

Point it at a smaller server limit and the plan changes:

```console
$ python -m batch_route_optimizer matrix --stops examples/stops.csv \
    --engine valhalla --max-table-coordinates 20 --dry-run
25x25 = 625 cells; engine limit 20 coordinates/request -> block side 10 (using 10);
9 request(s) at concurrency 8
```

### 3. Solve

```console
$ python -m batch_route_optimizer solve \
    --stops examples/stops.csv \
    --depots examples/depots.csv \
    --vehicles examples/fleet.csv \
    --engine fake --time-budget 5 --seed 7 --out out/

matrix: 27x27 nodes, 1 block(s), 0 from cache
       Solution summary
Objective              duration
Cost                    5,110.9
Vehicles used                 3
Stops served                 25
Stops unassigned              0
Total travel           01:25:11
Total distance         71.04 km
Total waiting          05:27:55
Mean utilisation          80.8%
Improving moves found        17
Moves applied                 4
Elapsed                   0.02s
Seed                          7

                                              Routes
┏━━━━━━━━━━━━━┳━━━━━━━┳━━━━━━┳━━━━━┳━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━┓
┃ Vehicle     ┃ Stops ┃ Load ┃ Cap ┃ Util ┃   Travel ┃ Distance ┃     Wait ┃    Start ┃      End ┃
┡━━━━━━━━━━━━━╇━━━━━━━╇━━━━━━╇━━━━━╇━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━┩
│ van_north#1 │     9 │  109 │ 120 │  91% │ 00:27:38 │  23.0 km │ 00:45:20 │ 08:00:00 │ 10:19:58 │
│ van_north#2 │     6 │   73 │ 120 │  61% │ 00:22:59 │  19.2 km │ 01:45:10 │ 08:00:00 │ 10:52:09 │
│ van_south#1 │    10 │  109 │ 120 │  91% │ 00:34:35 │  28.8 km │ 02:57:24 │ 08:00:00 │ 12:38:59 │
└─────────────┴───────┴──────┴─────┴──────┴──────────┴──────────┴──────────┴──────────┴──────────┘
wrote out/solution.{csv,json,geojson}
```

Against a real engine, swap `--engine fake` for `--engine osrm --url http://localhost:5000`.

### 4. Read the plan

`out/solution.csv` is one row per visited node, depots included, with arrival and
departure clock times and running load:

```csv
vehicle_id,sequence,node_id,node_type,lat,lon,arrival_s,arrival_hms,service_start_s,departure_s,wait_s,demand,cumulative_load,leg_duration_s,leg_distance_m
van_north#1,0,depot_north,depot,52.53,13.385,28800.0,08:00:00,28800.0,28800.0,0.0,0.0,0.0,0.0,0.0
van_north#1,1,s13,stop,52.548,13.355,29066.5,08:04:27,30600.0,30960.0,1533.5,9.0,9.0,266.5,3705.0
van_north#1,2,s14,stop,52.529,13.33,31213.1,08:40:13,32400.0,33000.0,1186.9,17.0,26.0,253.1,3517.8
van_north#1,3,s15,stop,52.5211,13.305,33178.2,09:12:58,33178.2,33598.2,0.0,11.0,37.0,178.2,2477.6
```

`out/solution.geojson` drops straight onto a map: one `LineString` per vehicle,
one `Point` per stop carrying its arrival time, plus the unassigned stops with
their reason. Add `--geometry` to fetch real road polylines from the engine
instead of straight legs.

### 5. When stops get dropped, ask why

Squeeze the fleet and the report tells you what happened, stop by stop:

```console
$ python -m batch_route_optimizer solve ... --max-vehicles 2

                                        Unassigned stops
┏━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃ Stop ┃ Reason     ┃ Detail                                          ┃ Suggested fix                 ┃
┡━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┩
│ s12  │ no_vehicle │ s12 is servable on its own but no vehicle had   │ add vehicles or extend shifts │
│      │            │ spare capacity or time once the rest of the     │                               │
│      │            │ fleet was loaded                                │                               │
└──────┴────────────┴─────────────────────────────────────────────────┴───────────────────────────────┘
```

The five reasons, in the precedence order they are diagnosed:

| Reason | Means |
| --- | --- |
| `unreachable` | The engine cannot route between this stop and any depot. Almost always a bad coordinate or a stop that snapped behind a barrier. |
| `capacity` | Demand exceeds every vehicle that could serve it. |
| `time_window` | The stop cannot be served even as the only stop on a route. |
| `max_stops` | A per-vehicle stop cap left no room. |
| `no_vehicle` | Nothing intrinsic is wrong; the fleet simply ran out. |

`solve` exits **3** when any stop is unassigned, so a scheduled run can alert on it.

## Input formats

CSV, JSON (array of objects) and GeoJSON (`FeatureCollection` of `Point`
features, properties carrying the fields) are all accepted, chosen by file
extension. Common column spellings are normalised — `lng`/`long`/`longitude`,
`qty`/`quantity`/`weight`, `due_time`/`latest`/`window_end` all work.

### Stops

| Column | Required | Meaning |
| --- | --- | --- |
| `id` | yes | Unique across stops **and** depots. |
| `lat`, `lon` | yes | WGS84 degrees. |
| `demand` | no | Load consumed at this stop. Default `0`. |
| `service_time` | no | Dwell time. Seconds or `HH:MM[:SS]`. Default `0`. |
| `tw_start`, `tw_end` | no | Hard service window. Seconds or `HH:MM[:SS]`. |
| `priority` | no | Reserved for prioritised dropping. |
| `type` | no | Set to `depot` to promote a row to a depot when `--depots` is omitted. |

### Depots

`id`, `lat`, `lon`, and optionally `tw_start` / `tw_end` for opening hours.

### Fleet

| Column | Required | Meaning |
| --- | --- | --- |
| `id` | yes | Vehicle id. With `count > 1` it is suffixed `#1`, `#2`, … |
| `capacity` | no | Load limit. Omitted means uncapacitated. |
| `depot` / `start_depot` | if multi-depot | Where the vehicle starts. |
| `end_depot` | no | Defaults to the start depot. |
| `shift_start`, `shift_end` | no | Shift window. Seconds or `HH:MM[:SS]`. |
| `max_stops` | no | Per-route stop cap. |
| `count` | no | Number of identical vehicles. Default `1`. |

Times are seconds from a planning epoch, or clock strings. Hours above 24 are
allowed (`26:00` = 2am the next day) for overnight shifts.

## CLI reference

### Options shared by `solve` and `matrix`

| Flag | Default | Meaning |
| --- | --- | --- |
| `--engine {osrm,valhalla,fake}` | `osrm` | Routing engine. `fake` runs fully offline. |
| `--url TEXT` | per engine | Engine base URL (`http://localhost:5000` / `:8002`). |
| `--profile TEXT` | `driving` | Routing profile; mapped to a Valhalla costing model automatically. |
| `--concurrency INT` | `8` | Maximum simultaneous table requests. |
| `--max-table-coordinates INT` | `100` / `50` | The engine's per-request coordinate limit. |
| `--block-size INT` | derived | Force a block side instead of deriving `limit // 2`. |
| `--cache-dir PATH` | `.route-matrix-cache` | On-disk block cache location. |
| `--no-cache` | off | Disable the cache entirely. |
| `--retries INT` | `4` | Total attempts per request; `1` disables retrying. |
| `--seed INT` | `0` | Seeds jitter and the local-search move ordering. |

### `solve`

| Flag | Default | Meaning |
| --- | --- | --- |
| `--stops PATH` | required | Stops file. |
| `--depots PATH` | — | Depots file; if omitted, `type=depot` rows in the stops file are used. |
| `--vehicles PATH` | — | Fleet file; if omitted, one uncapacitated vehicle is assumed. |
| `--time-budget FLOAT` | `5.0` | Seconds of local-search improvement. |
| `--strategy {first,best}` | `best` | Accept the first improving move, or the best in the neighbourhood. |
| `--objective {duration,distance}` | `duration` | What the solver minimises. |
| `--savings-lambda FLOAT` | `1.0` | Route-shape parameter, `0.0`–`3.0`. |
| `--max-vehicles INT` | — | Hard cap on routes; surplus stops are reported as unassigned. |
| `--out PATH` | — | Directory for `solution.csv`, `solution.json`, `solution.geojson`. |
| `--geometry` | off | Fetch real road polylines for the GeoJSON (one request per route). |
| `--show-sequences` | off | Print each route's stop order. |
| `--quiet` | off | Machine-friendly one-line-per-metric summary. |

Exit codes: `0` success, `2` bad input or engine error, `3` solved but some stops
are unassigned.

### `matrix`

| Flag | Default | Meaning |
| --- | --- | --- |
| `--stops PATH` | — | Points for a full square matrix. |
| `--sources PATH`, `--targets PATH` | — | Rectangular many-to-many mode. |
| `--format {wide,long,json}` | `long` | `wide` = duration grid; `long` = one row per pair; `json` = full payload. |
| `--out PATH` | stdout | Output file. |
| `--dry-run` | off | Print the request plan (block size, request count) and stop. |

### `validate`

`--stops`, `--depots`, `--vehicles`, `--profile`. Exits `1` on warnings, `2` on
structural errors. Never contacts an engine.

### `report`

`report SOLUTION_JSON [--show-sequences]` re-renders a saved `solution.json`
without re-solving — useful in CI, or for handing a plan to someone who does not
have the input files.

## Python API

```python
import asyncio
from batch_route_optimizer import MatrixBuilder, OSRMClient, SolverOptions, load_problem
from batch_route_optimizer.solver import solve

problem = load_problem(
    stops="examples/stops.csv",
    depots="examples/depots.csv",
    vehicles="examples/fleet.csv",
)

async def build():
    async with OSRMClient("http://localhost:5000") as client:
        builder = MatrixBuilder(client, concurrency=16)
        ids = [d.id for d in problem.depots] + [s.id for s in problem.stops]
        coords = [d.coord for d in problem.depots] + [s.coord for s in problem.stops]
        return await builder.build(ids, coords, profile="driving")

matrix = asyncio.run(build())
solution, stats = solve(problem, matrix, SolverOptions(seed=42, time_budget_s=30))

for route in solution.used_routes:
    print(route.vehicle_id, route.stops)
for dropped in solution.unassigned:
    print(dropped.stop_id, dropped.reason, dropped.detail)
```

`solve()` never performs I/O — swap `OSRMClient` for `FakeClient` and the same
code runs with no server at all.

## Limitations

Worth knowing before you rely on it:

- **Heuristic, not exact.** Savings construction plus local search gives good
  solutions quickly; it does not prove optimality. For instances small enough for
  an exact method, use one.
- **Practical size is a few hundred stops.** The matrix is dense and held in
  memory (`O(n²)` floats), and the local search is pure Python. A thousand stops
  will work but will not be interactive.
- **One capacity dimension.** Not weight and volume and pallets simultaneously.
- **No pickup-and-delivery precedence**, no split deliveries, no driver breaks,
  no multi-day horizons.
- **Multi-depot uses nearest-depot assignment**, which is near-optimal for
  geographically separated territories and merely reasonable when they overlap.
- **Single time window per stop.** Multiple disjoint windows are not modelled.
- **`--geometry` costs one route request per vehicle** and is purely cosmetic; a
  failure degrades to straight legs rather than failing the run.
- **The cache never expires.** It is keyed on coordinates and profile only, so if
  you rebuild your OSM extract, pass a different `--cache-dir` or clear it.

## Development

```bash
pip install -e ".[dev]"
ruff check . && ruff format --check . && pytest -q
```

The test suite makes **zero network calls** — engine clients are exercised through
`httpx.MockTransport`, and everything else runs against `FakeClient`. See
[CONTRIBUTING.md](CONTRIBUTING.md).

## Related tools

Companion repositories, each covering one part of a self-hosted routing stack:

- [osrm-quickstart](https://github.com/geospatialrouting/osrm-quickstart) — get an OSRM server running from an OSM extract.
- [isochrone-service](https://github.com/geospatialrouting/isochrone-service) — travel-time polygons over the same engines.
- [speed-profile-builder](https://github.com/geospatialrouting/speed-profile-builder) — build custom speed profiles for a routing engine.

## Further reading

Background on the techniques this tool implements, if you want to understand the
trade-offs rather than just use the flags:

- [Async route matrix automation](https://www.geospatialrouting.com/routing-api-automation-fleet-integration/async-route-matrix-automation/) — the general shape of an automated matrix pipeline.
- [Parallel distance matrix requests](https://www.geospatialrouting.com/routing-api-automation-fleet-integration/async-route-matrix-automation/parallel-distance-matrix-requests-with-aiohttp/) — concurrency limits, backoff, and what actually saturates a self-hosted engine.
- [Chunking large origin/destination matrices](https://www.geospatialrouting.com/routing-api-automation-fleet-integration/async-route-matrix-automation/chunking-large-origin-destination-matrices/) — the block-planning problem this repo's `plan_blocks()` solves.
- [Inserting charging stops in route optimization](https://www.geospatialrouting.com/routing-api-automation-fleet-integration/ev-fleet-charging-aware-route-optimization/inserting-charging-stops-in-route-optimization/) — how insertion heuristics extend to EV constraints.
- [Custom cost functions for routing solvers](https://www.geospatialrouting.com/python-routing-engines-isochrone-mapping/custom-cost-functions-for-routing-solvers/) — shaping the objective beyond plain duration or distance.

More on self-hosted routing at [geospatialrouting.com](https://www.geospatialrouting.com).

## License

MIT — see [LICENSE](LICENSE).

---

Maintained by [geospatialrouting.com](https://www.geospatialrouting.com).
