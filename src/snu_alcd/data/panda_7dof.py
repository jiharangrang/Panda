"""Panda 7-DoF uniform collision-distance 데이터 생성."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from snu_alcd.collision.panda_ground_truth import (
    DEFAULT_GROUND_TRUTH_QUERY_LIMIT,
    closest_panda_collision,
)
from snu_alcd.simulation.panda_model import (
    PANDA_ARM_JOINT_NAMES,
    get_panda_arm_joint_limits,
    reset_panda_collision_configuration,
)


PANDA_ARM_DOF = len(PANDA_ARM_JOINT_NAMES)
PANDA_NEAREST_SOURCE_DTYPE = np.dtype("<U11")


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
    """Panda 7개 관절의 유한한 하한·상한 행렬인지 검사한다."""
    limits = np.asarray(joint_limits, dtype=float)
    expected_shape = (PANDA_ARM_DOF, 2)

    if limits.shape != expected_shape:
        raise ValueError(f"joint_limits must have shape {expected_shape}")
    if not np.all(np.isfinite(limits)):
        raise ValueError("joint_limits must contain only finite values")
    if np.any(limits[:, 0] >= limits[:, 1]):
        raise ValueError("each joint minimum must be smaller than its maximum")

    return limits


def _validated_joint_angle_batch(
    joint_angles: ArrayLike,
) -> NDArray[np.float64]:
    """여러 Panda 관절각을 담은 유한한 행렬인지 검사한다."""
    angles = np.asarray(joint_angles, dtype=float)

    if angles.ndim != 2 or angles.shape[1] != PANDA_ARM_DOF:
        raise ValueError(
            "joint_angles must have shape (number_of_samples, 7)"
        )
    if angles.shape[0] == 0:
        raise ValueError("joint_angles must contain at least one sample")
    if not np.all(np.isfinite(angles)):
        raise ValueError("joint_angles must contain only finite values")

    return angles


def calculate_panda_7dof_collision_batch(
    joint_angles: ArrayLike,
    panda_body_id: int,
    obstacle_body_ids: Sequence[int],
    physics_client_id: int,
    *,
    max_distance: float = DEFAULT_GROUND_TRUTH_QUERY_LIMIT,
) -> tuple[NDArray[np.float64], NDArray[np.str_]]:
    """관절각마다 통합 GT 거리와 그 최솟값의 출처를 계산한다.

    관절각 입력 형태는 ``(number_of_samples, 7)``, 거리 반환 형태는
    ``(number_of_samples, 1)``, nearest-source 반환 형태는
    ``(number_of_samples,)``이다. nearest source는 ``environment`` 또는
    ``self``이다. 충돌하지 않은 표본에서는 둘 중 더 가까운 대상을
    뜻한다.
    """
    angle_batch = _validated_joint_angle_batch(joint_angles)
    distances = np.empty((angle_batch.shape[0], 1), dtype=float)
    nearest_sources = np.empty(
        (angle_batch.shape[0],),
        dtype=PANDA_NEAREST_SOURCE_DTYPE,
    )

    for sample_index, joint_angle in enumerate(angle_batch):
        reset_panda_collision_configuration(
            panda_body_id,
            joint_angle,
            physics_client_id,
        )
        closest_point = closest_panda_collision(
            panda_body_id,
            obstacle_body_ids,
            physics_client_id,
            max_distance=max_distance,
        )
        distances[sample_index, 0] = closest_point.distance
        nearest_sources[sample_index] = closest_point.source

    return distances, nearest_sources


def sample_uniform_panda_7dof_joint_angles(
    num_samples: int,
    joint_limits: ArrayLike,
    *,
    seed: int | None = None,
) -> NDArray[np.float64]:
    """관절 한계 안에서 재현 가능한 uniform ``(N, 7)`` 표본을 만든다."""
    sample_count = _validated_sample_count(num_samples)
    limits = _validated_joint_limits(joint_limits)
    random_generator = np.random.default_rng(seed)

    return random_generator.uniform(
        low=limits[:, 0],
        high=limits[:, 1],
        size=(sample_count, PANDA_ARM_DOF),
    )


def generate_uniform_panda_7dof_dataset(
    num_samples: int,
    panda_body_id: int,
    obstacle_body_ids: Sequence[int],
    physics_client_id: int,
    *,
    seed: int | None = None,
    max_distance: float = DEFAULT_GROUND_TRUTH_QUERY_LIMIT,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.str_],
]:
    """URDF 관절 한계에서 uniform 표본과 통합 GT 정답을 생성한다.

    반환값은 차례대로 ``(num_samples, 7)`` 관절각, ``(num_samples, 1)``
    signed distance, ``(num_samples,)`` nearest source 배열이다.
    """
    joint_limits = _validated_joint_limits(
        get_panda_arm_joint_limits(panda_body_id, physics_client_id)
    )
    joint_angles = sample_uniform_panda_7dof_joint_angles(
        num_samples,
        joint_limits,
        seed=seed,
    )
    distances, nearest_sources = calculate_panda_7dof_collision_batch(
        joint_angles,
        panda_body_id,
        obstacle_body_ids,
        physics_client_id,
        max_distance=max_distance,
    )

    return joint_angles, distances, nearest_sources
