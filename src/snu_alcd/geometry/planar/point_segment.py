"""2차원 점과 선분 사이의 최근접점과 최소거리 계산."""

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _as_planar_point(value: ArrayLike, name: str) -> NDArray[np.float64]:
    """입력을 유한한 2차원 좌표 배열로 변환한다."""
    point = np.asarray(value, dtype=float)

    if point.shape != (2,):
        raise ValueError(f"{name} must contain exactly two values: [x, y]")
    if not np.all(np.isfinite(point)):
        raise ValueError(f"{name} must contain only finite values")

    return point


def closest_point_on_segment(
    point: ArrayLike,
    segment_start: ArrayLike,
    segment_end: ArrayLike,
) -> NDArray[np.float64]:
    """주어진 점과 가장 가까운 선분 위의 점을 반환한다."""
    point_array = _as_planar_point(point, "point")
    start_array = _as_planar_point(segment_start, "segment_start")
    end_array = _as_planar_point(segment_end, "segment_end")

    segment_direction = end_array - start_array
    segment_length_squared = float(np.dot(segment_direction, segment_direction))

    if segment_length_squared == 0.0:
        return start_array.copy()

    start_to_point = point_array - start_array
    projection_parameter = float(
        np.dot(start_to_point, segment_direction) / segment_length_squared
    )
    clipped_parameter = float(np.clip(projection_parameter, 0.0, 1.0))

    return start_array + clipped_parameter * segment_direction


def point_to_segment_distance(
    point: ArrayLike,
    segment_start: ArrayLike,
    segment_end: ArrayLike,
) -> float:
    """2차원 점과 선분 사이의 최소 유클리드 거리를 반환한다."""
    point_array = _as_planar_point(point, "point")
    closest_point = closest_point_on_segment(
        point=point_array,
        segment_start=segment_start,
        segment_end=segment_end,
    )

    return float(np.linalg.norm(point_array - closest_point))
