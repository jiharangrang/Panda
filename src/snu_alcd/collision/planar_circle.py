"""평면 capsule 링크와 원형 장애물 사이의 signed distance 계산."""

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from snu_alcd.geometry.planar.point_segment import point_to_segment_distance


DEFAULT_LINK_RADIUS = 0.05


@dataclass(frozen=True)
class CircleObstacle:
    """중심 좌표와 반지름으로 표현한 원형 장애물."""

    center: ArrayLike
    radius: float

    def __post_init__(self) -> None:
        """장애물 값을 검사하고 일관된 숫자 형식으로 저장한다."""
        center = np.asarray(self.center, dtype=float)
        radius = float(self.radius)

        if center.shape != (2,):
            raise ValueError("center must contain exactly two values: [x, y]")
        if not np.all(np.isfinite(center)):
            raise ValueError("center must contain only finite values")
        if not np.isfinite(radius) or radius <= 0.0:
            raise ValueError("radius must be a positive finite value")

        object.__setattr__(self, "center", (float(center[0]), float(center[1])))
        object.__setattr__(self, "radius", radius)


def _validated_link_radius(link_radius: float) -> float:
    """링크 반지름이 유한한 음이 아닌 값인지 검사한다."""
    radius = float(link_radius)

    if not np.isfinite(radius) or radius < 0.0:
        raise ValueError("link_radius must be a non-negative finite value")

    return radius


def _validated_joint_positions(
    joint_positions: ArrayLike,
) -> NDArray[np.float64]:
    """연속된 링크를 만들 수 있는 평면 관절 좌표인지 검사한다."""
    positions = np.asarray(joint_positions, dtype=float)

    if positions.ndim != 2 or positions.shape[1] != 2:
        raise ValueError("joint_positions must have shape (number_of_points, 2)")
    if positions.shape[0] < 2:
        raise ValueError("joint_positions must contain at least two points")
    if not np.all(np.isfinite(positions)):
        raise ValueError("joint_positions must contain only finite values")

    return positions


def link_circle_signed_distance(
    segment_start: ArrayLike,
    segment_end: ArrayLike,
    obstacle: CircleObstacle,
    link_radius: float = DEFAULT_LINK_RADIUS,
) -> float:
    """capsule 링크 하나와 원형 장애물 하나의 signed distance를 반환한다."""
    radius = _validated_link_radius(link_radius)
    centerline_distance = point_to_segment_distance(
        point=obstacle.center,
        segment_start=segment_start,
        segment_end=segment_end,
    )

    return centerline_distance - (obstacle.radius + radius)


def pairwise_collision_distances(
    joint_positions: ArrayLike,
    obstacles: Sequence[CircleObstacle],
    link_radius: float = DEFAULT_LINK_RADIUS,
) -> NDArray[np.float64]:
    """모든 연속 링크와 모든 장애물 조합의 signed distance를 반환한다."""
    positions = _validated_joint_positions(joint_positions)
    radius = _validated_link_radius(link_radius)
    obstacle_list = tuple(obstacles)

    if not obstacle_list:
        raise ValueError("obstacles must contain at least one CircleObstacle")
    if not all(isinstance(obstacle, CircleObstacle) for obstacle in obstacle_list):
        raise TypeError("obstacles must contain only CircleObstacle values")

    number_of_links = positions.shape[0] - 1
    distances = np.empty((number_of_links, len(obstacle_list)), dtype=float)

    for link_index in range(number_of_links):
        for obstacle_index, obstacle in enumerate(obstacle_list):
            distances[link_index, obstacle_index] = link_circle_signed_distance(
                segment_start=positions[link_index],
                segment_end=positions[link_index + 1],
                obstacle=obstacle,
                link_radius=radius,
            )

    return distances


def minimum_collision_distance(
    joint_positions: ArrayLike,
    obstacles: Sequence[CircleObstacle],
    link_radius: float = DEFAULT_LINK_RADIUS,
) -> float:
    """로봇의 모든 링크와 장애물 조합 중 최소 signed distance를 반환한다."""
    distances = pairwise_collision_distances(
        joint_positions=joint_positions,
        obstacles=obstacles,
        link_radius=link_radius,
    )

    return float(np.min(distances))
