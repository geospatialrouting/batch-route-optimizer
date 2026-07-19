"""Distance/duration matrices: representation, chunking and concurrent assembly.

The matrix is the expensive part of any batch-routing job. A 400-stop problem is
160,000 cells, and no self-hosted engine will accept that in one request. This
module turns "give me the full matrix" into a plan of sub-blocks that respect the
engine's coordinate limit, issues them with bounded concurrency, retries the ones
that fail, caches what it gets, and reassembles the pieces into one dense matrix.

Background: <https://www.geospatialrouting.com/routing-api-automation-fleet-integration/async-route-matrix-automation/chunking-large-origin-destination-matrices/>
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field

from .cache import MatrixCache
from .clients.base import RoutingClient, TableResult

INF = float("inf")


@dataclass(frozen=True, slots=True)
class Block:
    """A rectangular sub-region of the matrix, as half-open index ranges."""

    row_start: int
    row_stop: int
    col_start: int
    col_stop: int

    @property
    def n_rows(self) -> int:
        return self.row_stop - self.row_start

    @property
    def n_cols(self) -> int:
        return self.col_stop - self.col_start

    @property
    def n_cells(self) -> int:
        return self.n_rows * self.n_cols

    def rows(self) -> range:
        return range(self.row_start, self.row_stop)

    def cols(self) -> range:
        return range(self.col_start, self.col_stop)


def max_block_side(max_coordinates: int) -> int:
    """Largest square block side that fits an engine's per-request coordinate limit.

    An OSRM ``/table`` request carries sources *and* destinations in one coordinate
    list, so an ``n × n`` block costs ``2n`` coordinates — the naive assumption that
    a 100-coordinate limit means 100×100 blocks is the classic way to get a wall of
    HTTP 400s.
    """
    if max_coordinates < 2:
        raise ValueError(f"max_coordinates must be at least 2, got {max_coordinates}")
    return max(1, max_coordinates // 2)


def plan_blocks(n_rows: int, n_cols: int, block_side: int) -> list[Block]:
    """Tile an ``n_rows × n_cols`` matrix into blocks of at most ``block_side`` per side.

    The final row/column band is a remainder block whenever ``block_side`` does not
    divide evenly, which is the case that most hand-rolled chunkers get wrong (they
    drop or duplicate the tail).
    """
    if n_rows <= 0 or n_cols <= 0:
        raise ValueError(f"matrix dimensions must be positive, got {n_rows}x{n_cols}")
    if block_side <= 0:
        raise ValueError(f"block_side must be positive, got {block_side}")
    blocks: list[Block] = []
    for r in range(0, n_rows, block_side):
        for c in range(0, n_cols, block_side):
            blocks.append(Block(r, min(r + block_side, n_rows), c, min(c + block_side, n_cols)))
    return blocks


def expected_block_count(n_rows: int, n_cols: int, block_side: int) -> int:
    """How many requests a plan will need — used for progress bars and dry runs."""
    return math.ceil(n_rows / block_side) * math.ceil(n_cols / block_side)


@dataclass
class Matrix:
    """A dense duration (and optional distance) matrix over named nodes.

    Unreachable pairs are stored as ``inf`` so arithmetic stays total, while
    :meth:`is_reachable` recovers the distinction the solver needs when explaining
    why a stop could not be served.
    """

    ids: list[str]
    coords: list[tuple[float, float]]
    durations: list[list[float]]
    distances: list[list[float]] | None = None
    profile: str = "driving"
    _index: dict[str, int] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        n = len(self.ids)
        if len(self.coords) != n:
            raise ValueError(f"{n} ids but {len(self.coords)} coordinates")
        if len(self.durations) != n or any(len(row) != n for row in self.durations):
            raise ValueError(f"durations must be a square {n}x{n} matrix")
        if self.distances is not None and (
            len(self.distances) != n or any(len(row) != n for row in self.distances)
        ):
            raise ValueError(f"distances must be a square {n}x{n} matrix")
        self._index = {node_id: i for i, node_id in enumerate(self.ids)}
        if len(self._index) != n:
            raise ValueError("matrix node ids must be unique")

    @property
    def size(self) -> int:
        return len(self.ids)

    def index(self, node_id: str) -> int:
        """Row/column index of ``node_id``."""
        try:
            return self._index[node_id]
        except KeyError:
            raise KeyError(
                f"{node_id!r} is not in this matrix (it has {self.size} nodes)"
            ) from None

    def duration(self, a: int | str, b: int | str) -> float:
        return self.durations[self._i(a)][self._i(b)]

    def distance(self, a: int | str, b: int | str) -> float:
        """Distance in metres; falls back to ``inf`` when the engine gave none."""
        if self.distances is None:
            return INF
        return self.distances[self._i(a)][self._i(b)]

    def cost(self, a: int | str, b: int | str, objective: str = "duration") -> float:
        return self.duration(a, b) if objective == "duration" else self.distance(a, b)

    def is_reachable(self, a: int | str, b: int | str) -> bool:
        return math.isfinite(self.duration(a, b))

    def unreachable_pairs(self) -> list[tuple[str, str]]:
        """All ordered pairs the engine could not connect, excluding self-pairs."""
        out = []
        for i, row in enumerate(self.durations):
            for j, v in enumerate(row):
                if i != j and not math.isfinite(v):
                    out.append((self.ids[i], self.ids[j]))
        return out

    def submatrix(self, ids: Sequence[str]) -> Matrix:
        """A new matrix restricted to ``ids``, preserving their given order."""
        idx = [self.index(i) for i in ids]
        return Matrix(
            ids=list(ids),
            coords=[self.coords[i] for i in idx],
            durations=[[self.durations[i][j] for j in idx] for i in idx],
            distances=(
                None
                if self.distances is None
                else [[self.distances[i][j] for j in idx] for i in idx]
            ),
            profile=self.profile,
        )

    def iter_pairs(self) -> Iterator[tuple[str, str, float, float]]:
        """Yield ``(from_id, to_id, duration_s, distance_m)`` for every ordered pair."""
        for i, a in enumerate(self.ids):
            for j, b in enumerate(self.ids):
                yield (a, b, self.durations[i][j], self.distance(i, j))

    def _i(self, key: int | str) -> int:
        return key if isinstance(key, int) else self.index(key)


@dataclass(slots=True)
class MatrixStats:
    """Bookkeeping about how a matrix was obtained."""

    blocks_planned: int = 0
    blocks_fetched: int = 0
    blocks_from_cache: int = 0
    cells: int = 0
    unreachable_cells: int = 0

    @property
    def cache_hit_ratio(self) -> float:
        total = self.blocks_fetched + self.blocks_from_cache
        return 0.0 if total == 0 else self.blocks_from_cache / total


class MatrixBuilder:
    """Builds full matrices from a :class:`RoutingClient` with chunking + concurrency.

    Concurrency is bounded by a semaphore rather than left to ``asyncio.gather``'s
    natural unboundedness: a self-hosted OSRM will happily accept 500 simultaneous
    table requests and then thrash, so the useful setting is usually a small
    multiple of the server's thread count.
    """

    def __init__(
        self,
        client: RoutingClient,
        *,
        concurrency: int = 8,
        block_side: int | None = None,
        cache: MatrixCache | None = None,
        want_distances: bool = True,
    ) -> None:
        if concurrency < 1:
            raise ValueError(f"concurrency must be >= 1, got {concurrency}")
        self.client = client
        self.concurrency = concurrency
        self.cache = cache
        self.want_distances = want_distances
        limit = client.capabilities.max_table_coordinates
        self.block_side = block_side or max_block_side(limit)
        if self.block_side * 2 > limit:
            raise ValueError(
                f"block_side={self.block_side} needs {self.block_side * 2} coordinates per "
                f"request but the engine allows {limit}"
            )
        self.stats = MatrixStats()

    async def build(
        self,
        ids: Sequence[str],
        coords: Sequence[tuple[float, float]],
        *,
        profile: str = "driving",
    ) -> Matrix:
        """Build the full square matrix over ``ids``/``coords``."""
        if len(ids) != len(coords):
            raise ValueError(f"{len(ids)} ids but {len(coords)} coordinates")
        rows = await self.build_rectangular(list(coords), list(coords), profile=profile)
        durations, distances = rows
        return Matrix(
            ids=list(ids),
            coords=list(coords),
            durations=durations,
            distances=distances,
            profile=profile,
        )

    async def build_rectangular(
        self,
        sources: list[tuple[float, float]],
        targets: list[tuple[float, float]],
        *,
        profile: str = "driving",
    ) -> tuple[list[list[float]], list[list[float]] | None]:
        """Build an arbitrary ``sources × targets`` table, chunked and reassembled.

        Returns dense lists rather than a :class:`Matrix` because the many-to-many
        mode is genuinely rectangular and has no single id space.
        """
        if not sources or not targets:
            raise ValueError("a matrix needs at least one source and one target")
        blocks = plan_blocks(len(sources), len(targets), self.block_side)
        self.stats = MatrixStats(blocks_planned=len(blocks), cells=len(sources) * len(targets))
        durations = [[INF] * len(targets) for _ in sources]
        distances: list[list[float]] | None = (
            [[INF] * len(targets) for _ in sources] if self.want_distances else None
        )
        sem = asyncio.Semaphore(self.concurrency)

        async def run(block: Block) -> tuple[Block, TableResult]:
            src = [sources[i] for i in block.rows()]
            tgt = [targets[j] for j in block.cols()]
            cached = self.cache.get(src, tgt, profile) if self.cache else None
            if cached is not None:
                self.stats.blocks_from_cache += 1
                return block, cached
            async with sem:
                result = await self.client.table(
                    src, tgt, profile=profile, want_distances=self.want_distances
                )
            self.stats.blocks_fetched += 1
            if self.cache:
                self.cache.put(src, tgt, profile, result)
            return block, result

        for block, result in await asyncio.gather(*(run(b) for b in blocks)):
            _scatter(block, result, durations, distances)

        self.stats.unreachable_cells = sum(
            1
            for i in range(len(sources))
            for j in range(len(targets))
            if not math.isfinite(durations[i][j])
        )
        return durations, distances


def _scatter(
    block: Block,
    result: TableResult,
    durations: list[list[float]],
    distances: list[list[float]] | None,
) -> None:
    """Write one block's result into the right slice of the dense matrix.

    Validates the returned shape first: an engine silently returning a differently
    sized table (Valhalla does this if a location snaps to nothing) would otherwise
    corrupt neighbouring blocks in ways that are miserable to debug.
    """
    got = result.shape
    want = (block.n_rows, block.n_cols)
    if got != want:
        raise ValueError(
            f"engine returned a {got[0]}x{got[1]} table for a {want[0]}x{want[1]} block "
            f"at rows {block.row_start}:{block.row_stop}, cols {block.col_start}:{block.col_stop}"
        )
    for bi, i in enumerate(block.rows()):
        drow = result.durations[bi]
        for bj, j in enumerate(block.cols()):
            v = drow[bj]
            durations[i][j] = INF if v is None else float(v)
        if distances is not None and result.distances is not None:
            mrow = result.distances[bi]
            for bj, j in enumerate(block.cols()):
                v = mrow[bj]
                distances[i][j] = INF if v is None else float(v)
