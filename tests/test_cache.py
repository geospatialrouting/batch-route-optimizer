from __future__ import annotations

from batch_route_optimizer.cache import MatrixCache, block_key
from batch_route_optimizer.clients.base import TableResult

SRC = [(52.5, 13.4), (52.6, 13.5)]
TGT = [(52.7, 13.6)]
RESULT = TableResult(durations=[[100.0], [200.0]], distances=[[1000.0], [2000.0]])


def test_key_is_stable_across_calls():
    assert block_key(SRC, TGT, "driving") == block_key(SRC, TGT, "driving")


def test_key_changes_with_profile_namespace_order_and_coordinates():
    base = block_key(SRC, TGT, "driving")
    assert block_key(SRC, TGT, "bike") != base
    assert block_key(SRC, TGT, "driving", "other-extract") != base
    assert block_key(list(reversed(SRC)), TGT, "driving") != base
    assert block_key([(52.5, 13.401), (52.6, 13.5)], TGT, "driving") != base


def test_key_ignores_sub_centimetre_float_noise():
    noisy = [(52.5 + 1e-9, 13.4), (52.6, 13.5 - 1e-9)]
    assert block_key(noisy, TGT, "driving") == block_key(SRC, TGT, "driving")


def test_key_distinguishes_sources_from_targets():
    assert block_key(SRC, TGT, "driving") != block_key(TGT, SRC, "driving")


def test_put_then_get_round_trips(tmp_path):
    cache = MatrixCache(tmp_path)
    assert cache.get(SRC, TGT, "driving") is None
    cache.put(SRC, TGT, "driving", RESULT)
    got = cache.get(SRC, TGT, "driving")
    assert got is not None
    assert got.durations == RESULT.durations
    assert got.distances == RESULT.distances
    assert cache.stats == {"hits": 1, "misses": 1, "writes": 1}


def test_miss_on_a_different_block(tmp_path):
    cache = MatrixCache(tmp_path)
    cache.put(SRC, TGT, "driving", RESULT)
    assert cache.get(SRC, [(1.0, 1.0)], "driving") is None


def test_corrupt_record_degrades_to_a_miss(tmp_path):
    cache = MatrixCache(tmp_path)
    cache.put(SRC, TGT, "driving", RESULT)
    path = cache.path_for(block_key(SRC, TGT, "driving", cache.namespace))
    path.write_text("{not json", encoding="utf-8")
    assert cache.get(SRC, TGT, "driving") is None


def test_record_with_the_wrong_shape_is_a_miss(tmp_path):
    cache = MatrixCache(tmp_path)
    cache.put(SRC, TGT, "driving", RESULT)
    path = cache.path_for(block_key(SRC, TGT, "driving", cache.namespace))
    path.write_text('{"durations": [[1.0]]}', encoding="utf-8")
    assert cache.get(SRC, TGT, "driving") is None


def test_disabled_cache_never_reads_or_writes(tmp_path):
    cache = MatrixCache(tmp_path / "nope", enabled=False)
    cache.put(SRC, TGT, "driving", RESULT)
    assert cache.get(SRC, TGT, "driving") is None
    assert not (tmp_path / "nope").exists()


def test_namespaces_isolate_different_engines(tmp_path):
    a = MatrixCache(tmp_path, namespace="osrm-europe")
    b = MatrixCache(tmp_path, namespace="osrm-germany")
    a.put(SRC, TGT, "driving", RESULT)
    assert b.get(SRC, TGT, "driving") is None
    assert a.get(SRC, TGT, "driving") is not None


def test_clear_removes_every_block(tmp_path):
    cache = MatrixCache(tmp_path)
    cache.put(SRC, TGT, "driving", RESULT)
    cache.put(TGT, SRC, "driving", TableResult(durations=[[1.0, 2.0]]))
    assert cache.clear() == 2
    assert cache.get(SRC, TGT, "driving") is None


def test_records_are_sharded_by_key_prefix(tmp_path):
    cache = MatrixCache(tmp_path)
    key = block_key(SRC, TGT, "driving", cache.namespace)
    assert cache.path_for(key).parent.name == key[:2]
