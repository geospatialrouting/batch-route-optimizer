"""Client tests. Every HTTP call is served by an in-process httpx mock transport."""

from __future__ import annotations

import json

import httpx
import pytest

from batch_route_optimizer.clients import build_client
from batch_route_optimizer.clients.base import RoutingError
from batch_route_optimizer.clients.osrm import OSRMClient
from batch_route_optimizer.clients.retry import RetryPolicy, is_retryable, with_retry
from batch_route_optimizer.clients.valhalla import ValhallaClient, _decode_polyline6

BERLIN = [(52.52, 13.40), (52.50, 13.42)]
NO_RETRY = RetryPolicy(attempts=1)


def transport(handler):
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


# -- OSRM ------------------------------------------------------------------


async def test_osrm_table_sends_lon_lat_and_source_target_indices():
    seen: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["sources"] = request.url.params["sources"]
        seen["destinations"] = request.url.params["destinations"]
        seen["annotations"] = request.url.params["annotations"]
        return httpx.Response(
            200,
            json={"code": "Ok", "durations": [[0.0, 120.0]], "distances": [[0.0, 1500.0]]},
        )

    async with OSRMClient(client=transport(handler), retry=NO_RETRY) as client:
        result = await client.table([BERLIN[0]], BERLIN, profile="driving")

    assert seen["path"].startswith("/table/v1/driving/")
    assert "13.400000,52.520000" in seen["path"]
    assert seen["sources"] == "0"
    assert seen["destinations"] == "1;2"
    assert seen["annotations"] == "duration,distance"
    assert result.durations == [[0.0, 120.0]]
    assert result.shape == (1, 2)


async def test_osrm_omits_distances_when_not_wanted():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["annotations"] == "duration"
        return httpx.Response(200, json={"code": "Ok", "durations": [[0.0]]})

    async with OSRMClient(client=transport(handler), retry=NO_RETRY) as client:
        result = await client.table(
            [BERLIN[0]], [BERLIN[0]], profile="driving", want_distances=False
        )
    assert result.distances is None


async def test_osrm_surfaces_an_error_code_from_the_body():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"code": "NoSegment", "message": "no segment found"})

    async with OSRMClient(client=transport(handler), retry=NO_RETRY) as client:
        with pytest.raises(RoutingError, match="NoSegment"):
            await client.table([BERLIN[0]], [BERLIN[1]], profile="driving")


async def test_osrm_refuses_a_block_larger_than_the_coordinate_limit():
    async with OSRMClient(
        client=transport(lambda r: httpx.Response(200, json={})),
        max_table_coordinates=3,
        retry=NO_RETRY,
    ) as client:
        with pytest.raises(ValueError, match="allows 3"):
            await client.table(BERLIN, BERLIN, profile="driving")


async def test_osrm_rejects_an_empty_block():
    async with OSRMClient(client=transport(lambda r: httpx.Response(200)), retry=NO_RETRY) as c:
        with pytest.raises(ValueError, match="at least one source"):
            await c.table([], BERLIN, profile="driving")


async def test_osrm_route_geometry_returns_lat_lon_pairs():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["geometries"] == "geojson"
        return httpx.Response(
            200,
            json={
                "code": "Ok",
                "routes": [{"geometry": {"coordinates": [[13.40, 52.52], [13.41, 52.51]]}}],
            },
        )

    async with OSRMClient(client=transport(handler), retry=NO_RETRY) as client:
        geom = await client.route_geometry(BERLIN, profile="driving")
    assert geom == [(52.52, 13.40), (52.51, 13.41)]


async def test_osrm_route_geometry_short_circuits_a_single_waypoint():
    async with OSRMClient(client=transport(lambda r: httpx.Response(500)), retry=NO_RETRY) as c:
        assert await c.route_geometry([BERLIN[0]], profile="driving") == [BERLIN[0]]


# -- Valhalla --------------------------------------------------------------


async def test_valhalla_posts_locations_and_converts_km_to_metres():
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "sources_to_targets": [
                    [
                        {"from_index": 0, "to_index": 0, "time": 0, "distance": 0.0},
                        {"from_index": 0, "to_index": 1, "time": 300, "distance": 2.5},
                    ]
                ]
            },
        )

    async with ValhallaClient(client=transport(handler), retry=NO_RETRY) as client:
        result = await client.table([BERLIN[0]], BERLIN, profile="driving")

    assert seen["body"]["costing"] == "auto"
    assert seen["body"]["units"] == "km"
    assert seen["body"]["sources"] == [{"lat": 52.52, "lon": 13.40}]
    assert result.durations == [[0, 300]]
    assert result.distances == [[0.0, 2500.0]]


async def test_valhalla_reports_unreachable_cells_as_none():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"sources_to_targets": [[None]]})

    async with ValhallaClient(client=transport(handler), retry=NO_RETRY) as client:
        result = await client.table([BERLIN[0]], [BERLIN[1]], profile="driving")
    assert result.durations == [[None]]


async def test_valhalla_surfaces_engine_errors():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"error_code": 171, "error": "No suitable edges"})

    async with ValhallaClient(client=transport(handler), retry=NO_RETRY) as client:
        with pytest.raises(RoutingError, match="No suitable edges"):
            await client.table([BERLIN[0]], [BERLIN[1]], profile="driving")


@pytest.mark.parametrize(
    ("profile", "costing"),
    [
        ("driving", "auto"),
        ("car", "auto"),
        ("truck", "truck"),
        ("bike", "bicycle"),
        ("foot", "pedestrian"),
    ],
)
def test_valhalla_maps_profiles_onto_costing_models(profile, costing):
    assert ValhallaClient.costing_for(profile) == costing


def test_valhalla_rejects_an_unknown_profile():
    with pytest.raises(ValueError, match="unsupported profile"):
        ValhallaClient.costing_for("hovercraft")


def test_valhalla_polyline6_decoding_round_trips_known_points():
    # Encoded with precision 6 from (52.52, 13.4) and (52.51, 13.41).
    encoded = _encode_polyline6([(52.52, 13.40), (52.51, 13.41)])
    decoded = _decode_polyline6(encoded)
    assert decoded[0] == pytest.approx((52.52, 13.40))
    assert decoded[1] == pytest.approx((52.51, 13.41))


async def test_valhalla_route_geometry_stitches_legs():
    shape = _encode_polyline6([(52.52, 13.40), (52.51, 13.41)])

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"trip": {"legs": [{"shape": shape}, {"shape": shape}]}})

    async with ValhallaClient(client=transport(handler), retry=NO_RETRY) as client:
        geom = await client.route_geometry(BERLIN, profile="driving")
    assert len(geom) == 4


def _encode_polyline6(points: list[tuple[float, float]]) -> str:
    """Minimal precision-6 polyline encoder, used only to feed the decoder."""
    out: list[str] = []
    prev_lat = prev_lon = 0
    for lat, lon in points:
        ilat, ilon = round(lat * 1e6), round(lon * 1e6)
        for delta in (ilat - prev_lat, ilon - prev_lon):
            v = ~(delta << 1) if delta < 0 else (delta << 1)
            while v >= 0x20:
                out.append(chr((0x20 | (v & 0x1F)) + 63))
                v >>= 5
            out.append(chr(v + 63))
        prev_lat, prev_lon = ilat, ilon
    return "".join(out)


# -- retry -----------------------------------------------------------------


@pytest.mark.parametrize("status", [500, 502, 503, 504, 429, 408])
def test_retryable_statuses(status):
    response = httpx.Response(status, request=httpx.Request("GET", "http://x"))
    exc = httpx.HTTPStatusError("boom", request=response.request, response=response)
    assert is_retryable(exc)


@pytest.mark.parametrize("status", [400, 401, 404, 422])
def test_client_errors_are_not_retried(status):
    response = httpx.Response(status, request=httpx.Request("GET", "http://x"))
    exc = httpx.HTTPStatusError("boom", request=response.request, response=response)
    assert not is_retryable(exc)


def test_timeouts_are_retryable():
    assert is_retryable(httpx.ReadTimeout("slow"))
    assert is_retryable(httpx.ConnectError("down"))
    assert not is_retryable(ValueError("bad input"))


async def test_osrm_retries_5xx_then_succeeds():
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(503, text="unavailable")
        return httpx.Response(200, json={"code": "Ok", "durations": [[0.0]]})

    policy = RetryPolicy(attempts=4, base_delay_s=0.0, jitter=False)
    async with OSRMClient(client=transport(handler), retry=policy) as client:
        result = await client.table([BERLIN[0]], [BERLIN[0]], profile="driving")
    assert result.durations == [[0.0]]
    assert calls["n"] == 3


async def test_osrm_gives_up_after_persistent_5xx():
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(502, text="bad gateway")

    policy = RetryPolicy(attempts=3, base_delay_s=0.0, jitter=False)
    async with OSRMClient(client=transport(handler), retry=policy) as client:
        with pytest.raises(RoutingError) as exc:
            await client.table([BERLIN[0]], [BERLIN[0]], profile="driving")
    assert calls["n"] == 3
    assert exc.value.status == 502


async def test_retry_gives_up_and_reports_the_attempt_count():
    slept: list[float] = []

    async def fail():
        raise httpx.ReadTimeout("too slow")

    async def fake_sleep(d: float) -> None:
        slept.append(d)

    with pytest.raises(RoutingError, match="after 3 attempt"):
        await with_retry(
            fail,
            policy=RetryPolicy(attempts=3, base_delay_s=1.0, jitter=False),
            engine="osrm",
            sleep=fake_sleep,
        )
    assert slept == [1.0, 2.0]


async def test_retry_does_not_retry_a_client_error():
    calls = {"n": 0}

    async def fail():
        calls["n"] += 1
        response = httpx.Response(400, request=httpx.Request("GET", "http://x"))
        raise httpx.HTTPStatusError("bad", request=response.request, response=response)

    with pytest.raises(RoutingError):
        await with_retry(fail, policy=RetryPolicy(attempts=5), engine="osrm")
    assert calls["n"] == 1


def test_backoff_is_capped_and_jittered():
    policy = RetryPolicy(base_delay_s=1.0, multiplier=2.0, max_delay_s=4.0, jitter=False)
    import random as _random

    rng = _random.Random(0)
    assert [policy.delay_for(i, rng) for i in range(1, 5)] == [1.0, 2.0, 4.0, 4.0]
    jittered = RetryPolicy(base_delay_s=1.0, jitter=True)
    values = [jittered.delay_for(1, _random.Random(s)) for s in range(5)]
    assert all(0.0 <= v <= 1.0 for v in values)
    assert len(set(values)) > 1


# -- factory ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("engine", "expected"), [("osrm", "osrm"), ("valhalla", "valhalla"), ("fake", "fake")]
)
def test_build_client_by_name(engine, expected):
    assert build_client(engine).name == expected


def test_build_client_rejects_an_unknown_engine():
    with pytest.raises(ValueError, match="unknown engine"):
        build_client("graphhopper")


def test_build_client_applies_the_coordinate_limit():
    client = build_client("osrm", "http://x:5000", max_table_coordinates=42)
    assert client.capabilities.max_table_coordinates == 42
    assert build_client("fake", max_table_coordinates=8).capabilities.max_table_coordinates == 8
