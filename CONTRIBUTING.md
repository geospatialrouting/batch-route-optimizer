# Contributing

Thanks for taking the time. This project stays small on purpose, so the bar is
"does it make the tool measurably better for someone routing a real fleet".

## Setup

```bash
git clone https://github.com/geospatialrouting/batch-route-optimizer.git
cd batch-route-optimizer
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

## Before you open a pull request

```bash
ruff check .
ruff format .
pytest -q
```

CI runs exactly these three on Python 3.11, 3.12 and 3.13.

## House rules

- **The test suite must never touch the network.** New engine support goes behind
  the `RoutingClient` interface in `src/batch_route_optimizer/clients/`, and its
  tests use `httpx.MockTransport` or `FakeClient`. A test that needs a live OSRM
  will not be merged.
- **The solver must not learn about HTTP.** Everything under `solver/` takes a
  `Matrix` and returns a `Solution`. If a change needs the solver to fetch
  something, the design is wrong.
- **Tests carry their reasoning.** Prefer instances whose optimum you can state
  in a comment over asserting whatever the code currently produces.
- Docstrings explain *why*. The *what* is usually already obvious from the name.
- No bare `except:`; catch the exceptions you actually expect.
- Type hints on everything public.

## Good first contributions

- Additional engine clients (GraphHopper, OpenRouteService) behind the existing seam.
- More local-search neighbourhoods (2-opt\*, cross-exchange, ejection chains).
- Pickup-and-delivery precedence constraints.
- Better multi-depot assignment than nearest-depot (regret-based, for example).

## Reporting bugs

Include the input files (anonymised coordinates are fine), the exact command,
the engine and version you ran against, and what you expected instead. For a
solver bug, a small instance that reproduces it is worth ten paragraphs.
