"""손으로 계산한 값과 점-선분 최소거리 결과를 비교하는 테스트."""

import numpy as np

from snu_alcd.geometry.planar.point_segment import (
    closest_point_on_segment,
    point_to_segment_distance,
)


def test_projection_falls_inside_segment() -> None:
    """수직 투영점이 선분 내부에 있으면 그 점이 최근접점이다."""
    point = [1.0, 1.0]
    segment_start = [0.0, 0.0]
    segment_end = [2.0, 0.0]

    closest = closest_point_on_segment(point, segment_start, segment_end)
    distance = point_to_segment_distance(point, segment_start, segment_end)

    np.testing.assert_allclose(closest, [1.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(distance, 1.0, atol=1e-12)


def test_projection_falls_before_segment_start() -> None:
    """투영점이 선분 앞에 있으면 시작점이 최근접점이다."""
    point = [-1.0, 1.0]
    segment_start = [0.0, 0.0]
    segment_end = [2.0, 0.0]

    closest = closest_point_on_segment(point, segment_start, segment_end)
    distance = point_to_segment_distance(point, segment_start, segment_end)

    np.testing.assert_allclose(closest, segment_start, atol=1e-12)
    np.testing.assert_allclose(distance, np.sqrt(2.0), atol=1e-12)


def test_projection_falls_after_segment_end() -> None:
    """투영점이 선분 뒤에 있으면 끝점이 최근접점이다."""
    point = [3.0, 1.0]
    segment_start = [0.0, 0.0]
    segment_end = [2.0, 0.0]

    closest = closest_point_on_segment(point, segment_start, segment_end)
    distance = point_to_segment_distance(point, segment_start, segment_end)

    np.testing.assert_allclose(closest, segment_end, atol=1e-12)
    np.testing.assert_allclose(distance, np.sqrt(2.0), atol=1e-12)


def test_point_lies_on_segment() -> None:
    """점이 선분 위에 있으면 최소거리는 0이다."""
    point = [0.5, 0.0]
    segment_start = [0.0, 0.0]
    segment_end = [2.0, 0.0]

    closest = closest_point_on_segment(point, segment_start, segment_end)
    distance = point_to_segment_distance(point, segment_start, segment_end)

    np.testing.assert_allclose(closest, point, atol=1e-12)
    np.testing.assert_allclose(distance, 0.0, atol=1e-12)


def test_zero_length_segment_is_treated_as_a_point() -> None:
    """시작점과 끝점이 같으면 그 한 점까지의 거리를 계산한다."""
    point = [4.0, 6.0]
    segment_start = [1.0, 2.0]
    segment_end = [1.0, 2.0]

    closest = closest_point_on_segment(point, segment_start, segment_end)
    distance = point_to_segment_distance(point, segment_start, segment_end)

    np.testing.assert_allclose(closest, segment_start, atol=1e-12)
    np.testing.assert_allclose(distance, 5.0, atol=1e-12)
