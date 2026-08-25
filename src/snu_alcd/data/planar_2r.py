"""평면 2R 로봇의 uniform collision-distance 데이터 생성."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from snu_alcd.collision.planar_circle import (
    DEFAULT_LINK_RADIUS,
    CircleObstacle,
    minimum_collision_distance,
)
from snu_alcd.kinematics.planar_2r import forward_kinematics


DEFAULT_JOINT_LIMITS = (
    (0.0, 2.0 * np.pi),
    (0.0, 2.0 * np.pi),
)


def _validated_sample_count(num_samples: int) -> int:
    """데이터 개수가 양의 정수인지 검사한다."""
    if isinstance(num_samples, bool) or not isinstance(
        num_samples,
        (int, np.integer),
    ):
        raise TypeError("num_samples must be an integer")
    if num_samples <= 0:
        raise ValueError("num_samples must be positive")

    return int(num_samples)


def _validated_joint_limits(joint_limits: ArrayLike) -> NDArray[np.float64]:
    """두 관절의 최솟값과 최댓값을 담은 배열인지 검사한다."""
    limits = np.asarray(joint_limits, dtype=float)

    if limits.shape != (2, 2):
        raise ValueError("joint_limits must have shape (2, 2)")
    if not np.all(np.isfinite(limits)):
        raise ValueError("joint_limits must contain only finite values")
    if np.any(limits[:, 0] >= limits[:, 1]):
        raise ValueError("each joint minimum must be smaller than its maximum")

    return limits


def _validated_joint_angle_batch(
    joint_angles: ArrayLike,
) -> NDArray[np.float64]:
    """여러 2R 관절각을 행으로 담은 유한한 배열인지 검사한다."""
    angles = np.asarray(joint_angles, dtype=float)

    if angles.ndim != 2 or angles.shape[1] != 2:
        raise ValueError("joint_angles must have shape (number_of_samples, 2)")
    if angles.shape[0] == 0:
        raise ValueError("joint_angles must contain at least one sample")
    if not np.all(np.isfinite(angles)):
        raise ValueError("joint_angles must contain only finite values")

    return angles


def calculate_planar_2r_distances(
    joint_angles: ArrayLike,
    link_lengths: ArrayLike,
    obstacles: Sequence[CircleObstacle],
    link_radius: float = DEFAULT_LINK_RADIUS,
) -> NDArray[np.float64]:
    """주어진 2R 관절각마다 정확한 최소 signed distance를 계산한다.

    관절각 입력 형태는 ``(number_of_samples, 2)``, 반환하는 거리 형태는
    ``(number_of_samples, 1)``이다.
    """
    angle_batch = _validated_joint_angle_batch(joint_angles)
    obstacle_list = tuple(obstacles)
    distances = np.empty((angle_batch.shape[0], 1), dtype=float)

    for sample_index, joint_angle in enumerate(angle_batch):
        joint_positions = forward_kinematics(
            joint_angles=joint_angle,
            link_lengths=link_lengths,
        )
        distances[sample_index, 0] = minimum_collision_distance(
            joint_positions=joint_positions,
            obstacles=obstacle_list,
            link_radius=link_radius,
        )

    return distances


def generate_uniform_planar_2r_dataset(
    num_samples: int,
    link_lengths: ArrayLike,
    obstacles: Sequence[CircleObstacle],
    joint_limits: ArrayLike = DEFAULT_JOINT_LIMITS,
    seed: int | None = None,
    link_radius: float = DEFAULT_LINK_RADIUS,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """균일하게 뽑은 관절각과 정확한 최소 signed distance를 반환한다.

    관절각 행렬의 형태는 ``(num_samples, 2)``, 거리 행렬의 형태는
    ``(num_samples, 1)``이다. 거리 한 개는 두 링크와 모든 장애물 조합의
    signed distance 중 가장 작은 값이다.
    """
    sample_count = _validated_sample_count(num_samples)
    limits = _validated_joint_limits(joint_limits)
    obstacle_list = tuple(obstacles)
    random_generator = np.random.default_rng(seed)

    joint_angles = random_generator.uniform(
        low=limits[:, 0],
        high=limits[:, 1],
        size=(sample_count, 2),
    )
    distances = calculate_planar_2r_distances(
        joint_angles=joint_angles,
        link_lengths=link_lengths,
        obstacles=obstacle_list,
        link_radius=link_radius,
    )

    return joint_angles, distances
