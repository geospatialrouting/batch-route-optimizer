from __future__ import annotations

import pytest

from batch_route_optimizer.geo import bounding_box, haversine_m


def test_distance_to_self_is_zero():
    assert haversine_m(52.52, 13.40, 52.52, 13.40) == 0.0


def test_known_distance_berlin_to_hamburg():
    # Published great-circle distance is ~255 km.
    d = haversine_m(52.5200, 13.4050, 53.5511, 9.9937)
    assert 253_000 < d < 257_000


def test_distance_is_symmetric():
    a, b = (52.52, 13.40), (48.85, 2.35)
    assert haversine_m(*a, *b) == pytest.approx(haversine_m(*b, *a))


def test_antipodal_points_are_half_the_circumference():
    d = haversine_m(0.0, 0.0, 0.0, 180.0)
    assert d == pytest.approx(20_015_000, rel=1e-3)


def test_one_degree_of_latitude_is_about_111km():
    assert haversine_m(0.0, 0.0, 1.0, 0.0) == pytest.approx(111_195, rel=1e-3)


def test_bounding_box_covers_every_point():
    points = [(52.5, 13.4), (48.9, 2.3), (53.6, 10.0)]
    assert bounding_box(points) == (48.9, 2.3, 53.6, 13.4)


def test_bounding_box_of_a_single_point_is_degenerate():
    assert bounding_box([(1.0, 2.0)]) == (1.0, 2.0, 1.0, 2.0)


def test_bounding_box_rejects_an_empty_list():
    with pytest.raises(ValueError, match="at least one point"):
        bounding_box([])
