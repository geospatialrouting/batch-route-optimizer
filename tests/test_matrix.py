from __future__ import annotations

import asyncio
import math

import pytest

from batch_route_optimizer.cache import MatrixCache
from batch_route_optimizer.clients.base import TableResult
from batch_route_optimizer.clients.fake import FakeClient
from batch_route_optimizer.matrix import (
    Block,
    Matrix,
    MatrixBuilder,
    _scatter,
    expected_block_count,
    max_block_side,
    plan_blocks,
)

COORDS = [(52.50 + 0.01 * i, 13.40 + 0.005 * i) for i in range(11)]
IDS = [f"n{i}" for i in range(11)]


# -- chunking --------------------------------------------------------------


@pytest.mark.parametrize(("limit", "expected"), [(2, 1), (10, 5), (100, 50), (51, 25), (3, 1)])
def test_max_block_side_halves_the_coordinate_limit(limit, expected):
    assert max_block_side(limit) == expected


def test_max_block_side_rejects_limits_below_two():
    with pytest.raises(ValueError, match="at least 2"):
        max_block_side(1)


def test_plan_blocks_tiles_evenly_divisible_matrix():
    blocks = plan_blocks(4, 4, 2)
    assert len(blocks) == 4
    assert all(b.n_rows == 2 and b.n_cols == 2 for b in blocks)
    assert sum(b.n_cells for b in blocks) == 16


def test_plan_blocks_handles_remainder_bands():
    blocks = plan_blocks(7, 5, 3)
    assert len(blocks) == expected_block_count(7, 5, 3) == 6
    assert sum(b.n_cells for b in blocks) == 35
    # Every cell covered exactly once.
    covered = {(i, j) for b in blocks for i in b.rows() for j in b.cols()}
    assert len(covered) == 35


def test_plan_blocks_single_block_when_side_exceeds_matrix():
    blocks = plan_blocks(3, 2, 50)
    assert blocks == [Block(0, 3, 0, 2)]


@pytest.mark.parametrize(("rows", "cols"), [(0, 3), (3, 0), (-1, 2)])
def test_plan_blocks_rejects_degenerate_dimensions(rows, cols):
    with pytest.raises(ValueError, match="dimensions must be positive"):
        plan_blocks(rows, cols, 2)


def test_plan_blocks_rejects_zero_block_side():
    with pytest.raises(ValueError, match="block_side must be positive"):
        plan_blocks(3, 3, 0)


# -- reassembly ------------------------------------------------------------


def test_scatter_writes_into_the_right_slice():
    durations = [[0.0] * 4 for _ in range(4)]
    block = Block(2, 4, 0, 2)
    result = TableResult(durations=[[1.0, 2.0], [3.0, 4.0]])
    _scatter(block, result, durations, None)
    assert durations[2][:2] == [1.0, 2.0]
    assert durations[3][:2] == [3.0, 4.0]
    assert durations[0] == [0.0] * 4


def test_scatter_maps_none_to_infinity():
    durations = [[0.0]]
    _scatter(Block(0, 1, 0, 1), TableResult(durations=[[None]]), durations, None)
    assert durations[0][0] == math.inf


def test_scatter_rejects_a_mismatched_block_shape():
    durations = [[0.0] * 4 for _ in range(4)]
    with pytest.raises(ValueError, match="returned a 1x1 table for a 2x2 block"):
        _scatter(Block(0, 2, 0, 2), TableResult(durations=[[1.0]]), durations, None)


# -- builder ---------------------------------------------------------------


async def test_builder_reassembles_a_chunked_matrix_identically_to_one_shot():
    small = FakeClient(max_table_coordinates=6)
    big = FakeClient(max_table_coordinates=1000)
    chunked = await MatrixBuilder(small).build(IDS, COORDS)
    whole = await MatrixBuilder(big, block_side=len(IDS)).build(IDS, COORDS)
    assert chunked.durations == whole.durations
    assert chunked.distances == whole.distances
    assert len(small.calls) > 1


async def test_builder_never_exceeds_the_engine_coordinate_limit():
    client = FakeClient(max_table_coordinates=10)
    await MatrixBuilder(client).build(IDS, COORDS)
    assert all(s + t <= 10 for s, t in client.block_sizes())


async def test_builder_block_count_matches_the_plan():
    client = FakeClient(max_table_coordinates=8)
    builder = MatrixBuilder(client)
    await builder.build(IDS, COORDS)
    assert builder.stats.blocks_planned == expected_block_count(11, 11, 4)
    assert len(client.calls) == builder.stats.blocks_planned


async def test_builder_honours_the_concurrency_limit():
    client = FakeClient(max_table_coordinates=4, delay_s=0.01)
    await MatrixBuilder(client, concurrency=2).build(IDS, COORDS)
    assert client.peak_concurrency <= 2
    assert len(client.calls) > 2


async def test_builder_uses_available_concurrency():
    client = FakeClient(max_table_coordinates=4, delay_s=0.02)
    await MatrixBuilder(client, concurrency=6).build(IDS, COORDS)
    assert client.peak_concurrency > 1


def test_builder_rejects_concurrency_below_one():
    with pytest.raises(ValueError, match="concurrency must be >= 1"):
        MatrixBuilder(FakeClient(), concurrency=0)


def test_builder_rejects_a_block_side_the_engine_cannot_serve():
    with pytest.raises(ValueError, match="needs 60 coordinates per request"):
        MatrixBuilder(FakeClient(max_table_coordinates=50), block_side=30)


async def test_builder_rejects_mismatched_ids_and_coordinates():
    with pytest.raises(ValueError, match="3 ids but 2 coordinates"):
        await MatrixBuilder(FakeClient()).build(["a", "b", "c"], COORDS[:2])


async def test_builder_rejects_an_empty_matrix():
    with pytest.raises(ValueError, match="at least one source"):
        await MatrixBuilder(FakeClient()).build_rectangular([], COORDS)


async def test_builder_produces_a_rectangular_many_to_many_table():
    client = FakeClient(max_table_coordinates=6)
    durations, distances = await MatrixBuilder(client).build_rectangular(COORDS[:5], COORDS[5:])
    assert len(durations) == 5
    assert all(len(row) == 6 for row in durations)
    assert distances is not None
    assert durations[0][0] == pytest.approx(client.cell(COORDS[0], COORDS[5], "driving")[0])


async def test_builder_marks_unreachable_cells_as_infinite():
    client = FakeClient(max_table_coordinates=100)
    client.mark_unreachable([(COORDS[0], COORDS[3])])
    matrix = await MatrixBuilder(client).build(IDS, COORDS)
    assert matrix.duration("n0", "n3") == math.inf
    assert not matrix.is_reachable("n0", "n3")
    assert ("n0", "n3") in matrix.unreachable_pairs()
    assert matrix.is_reachable("n3", "n0")


# -- caching integration ---------------------------------------------------


async def test_second_build_is_served_entirely_from_cache(tmp_path):
    cache = MatrixCache(tmp_path / "cache")
    first = FakeClient(max_table_coordinates=6)
    b1 = MatrixBuilder(first, cache=cache)
    m1 = await b1.build(IDS, COORDS)
    assert b1.stats.blocks_from_cache == 0

    second = FakeClient(max_table_coordinates=6)
    b2 = MatrixBuilder(second, cache=cache)
    m2 = await b2.build(IDS, COORDS)
    assert second.calls == []
    assert b2.stats.blocks_from_cache == b2.stats.blocks_planned
    assert b2.stats.cache_hit_ratio == 1.0
    assert m1.durations == m2.durations


async def test_changing_the_profile_misses_the_cache(tmp_path):
    cache = MatrixCache(tmp_path / "cache")
    client = FakeClient(max_table_coordinates=100)
    await MatrixBuilder(client, cache=cache).build(IDS, COORDS, profile="driving")
    n_after_first = len(client.calls)
    await MatrixBuilder(client, cache=cache).build(IDS, COORDS, profile="bike")
    assert len(client.calls) == n_after_first + 1


# -- Matrix object ---------------------------------------------------------


def test_matrix_rejects_a_non_square_duration_grid():
    with pytest.raises(ValueError, match="square 2x2 matrix"):
        Matrix(ids=["a", "b"], coords=[(0, 0), (1, 1)], durations=[[0.0, 1.0]])


def test_matrix_rejects_duplicate_ids():
    with pytest.raises(ValueError, match="unique"):
        Matrix(
            ids=["a", "a"],
            coords=[(0, 0), (1, 1)],
            durations=[[0.0, 1.0], [1.0, 0.0]],
        )


def test_matrix_index_error_names_the_missing_node():
    m = Matrix(ids=["a"], coords=[(0, 0)], durations=[[0.0]])
    with pytest.raises(KeyError, match="'zz' is not in this matrix"):
        m.index("zz")


def test_matrix_submatrix_preserves_requested_order():
    m = Matrix(
        ids=["a", "b", "c"],
        coords=[(0, 0), (1, 1), (2, 2)],
        durations=[[0, 1, 2], [10, 0, 3], [20, 30, 0]],
        distances=[[0, 1, 2], [10, 0, 3], [20, 30, 0]],
    )
    sub = m.submatrix(["c", "a"])
    assert sub.ids == ["c", "a"]
    assert sub.duration("c", "a") == 20
    assert sub.duration("a", "c") == 2


def test_matrix_distance_is_infinite_when_the_engine_gave_none():
    m = Matrix(ids=["a", "b"], coords=[(0, 0), (1, 1)], durations=[[0, 5], [5, 0]])
    assert m.distance("a", "b") == math.inf
    assert m.cost("a", "b", "duration") == 5


def test_matrix_iter_pairs_covers_every_ordered_pair():
    m = Matrix(ids=["a", "b"], coords=[(0, 0), (1, 1)], durations=[[0, 5], [7, 0]])
    pairs = list(m.iter_pairs())
    assert len(pairs) == 4
    assert ("a", "b", 5, math.inf) in pairs


def test_asyncio_is_actually_used_for_blocks():
    """Blocks must be issued concurrently, not sequentially awaited."""

    async def run() -> float:
        client = FakeClient(max_table_coordinates=4, delay_s=0.05)
        loop = asyncio.get_running_loop()
        started = loop.time()
        await MatrixBuilder(client, concurrency=16).build(IDS, COORDS)
        return loop.time() - started

    elapsed = asyncio.run(run())
    # 9 blocks x 50ms sequentially would be 450ms; concurrently it is ~50ms.
    assert elapsed < 0.35
