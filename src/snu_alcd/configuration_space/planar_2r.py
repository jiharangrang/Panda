"""평면 2R 로봇의 configuration-space 충돌 지도 계산."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from snu_alcd.collision.planar_circle import (
    DEFAULT_LINK_RADIUS,
    CircleObstacle,
    pairwise_collision_distances,
)
from snu_alcd.kinematics.planar_2r import forward_kinematics


def _validated_angle_values(values: ArrayLike, name: str) -> NDArray[np.float64]:
    """관절각 축을 유한한 1차원 배열로 변환한다."""
    angles = np.asarray(values, dtype=float)

    if angles.ndim != 1 or angles.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional array")
    if not np.all(np.isfinite(angles)):
        raise ValueError(f"{name} must contain only finite values")

    return angles


def compute_obstacle_collision_masks(
    q1_values: ArrayLike,
    q2_values: ArrayLike,
    link_lengths: ArrayLike,
    obstacles: Sequence[CircleObstacle],
    link_radius: float = DEFAULT_LINK_RADIUS,
) -> NDArray[np.bool_]:
    """각 관절각 격자점에서 장애물별 충돌 여부를 계산한다.

    반환 배열의 형태는 ``(장애물 수, q2 수, q1 수)``이다. 한 장애물의
    마스크는 두 링크 중 하나라도 그 장애물과 접촉하거나 겹치면 ``True``다.
    """
    q1_array = _validated_angle_values(q1_values, "q1_values")
    q2_array = _validated_angle_values(q2_values, "q2_values")
    obstacle_list = tuple(obstacles)

    if not obstacle_list:
        raise ValueError("obstacles must contain at least one CircleObstacle")

    collision_masks = np.zeros(
        (len(obstacle_list), q2_array.size, q1_array.size),
        dtype=bool,
    )

    for q2_index, q2 in enumerate(q2_array):
        for q1_index, q1 in enumerate(q1_array):
            joint_positions = forward_kinematics(
                joint_angles=[q1, q2],
                link_lengths=link_lengths,
            )
            pairwise_distances = pairwise_collision_distances(
                joint_positions=joint_positions,
                obstacles=obstacle_list,
                link_radius=link_radius,
            )
            collision_masks[:, q2_index, q1_index] = np.any(
                pairwise_distances <= 0.0,
                axis=0,
            )

    return collision_masks
