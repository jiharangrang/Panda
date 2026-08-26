"""Panda 7-DoF uniform collision-distance 데이터 생성 테스트."""

from collections.abc import Iterator

import numpy as np
import pybullet as pybullet
import pytest

from snu_alcd.collision.panda_ground_truth import closest_panda_collision
from snu_alcd.data.panda_7dof import (
    calculate_panda_7dof_collision_batch,
    generate_uniform_panda_7dof_dataset,
    sample_uniform_panda_7dof_joint_angles,
)
from snu_alcd.simulation.panda_model import (
    DEFAULT_PANDA_ARM_CONFIGURATION,
    connect_pybullet,
    get_panda_arm_joint_limits,
    load_panda,
    reset_panda_arm_configuration,
)
from snu_alcd.simulation.panda_obstacles import (
    PANDA_WORKBENCH_COLLISION_CONFIGURATION,
    load_compound_box_obstacles,
)


@pytest.fixture
def loaded_scene() -> Iterator[tuple[int, tuple[int, ...], int]]:
    """독립된 DIRECT client에 Panda와 고정 장애물 장면을 로딩한다."""
    physics_client_id = connect_pybullet(gui=False)
    panda_body_id = load_panda(physics_client_id)
    obstacle_body_ids = load_compound_box_obstacles(physics_client_id)
    yield panda_body_id, obstacle_body_ids, physics_client_id
    if pybullet.isConnected(physics_client_id):
        pybullet.disconnect(physicsClientId=physics_client_id)


def test_dataset_has_requested_shapes_and_urdf_joint_ranges(
    loaded_scene: tuple[int, tuple[int, ...], int],
) -> None:
    """입력·정답·출처 형태와 URDF 관절 한계를 지킨다."""
    panda_body_id, obstacle_body_ids, physics_client_id = loaded_scene
    joint_angles, distances, nearest_sources = (
        generate_uniform_panda_7dof_dataset(
            num_samples=6,
            panda_body_id=panda_body_id,
            obstacle_body_ids=obstacle_body_ids,
            physics_client_id=physics_client_id,
            seed=7,
        )
    )
    joint_limits = get_panda_arm_joint_limits(
        panda_body_id,
        physics_client_id,
    )

    assert joint_angles.shape == (6, 7)
    assert distances.shape == (6, 1)
    assert nearest_sources.shape == (6,)
    assert joint_angles.dtype == np.float64
    assert distances.dtype == np.float64
    assert np.issubdtype(nearest_sources.dtype, np.str_)
    assert np.all(joint_angles >= joint_limits[:, 0])
    assert np.all(joint_angles <= joint_limits[:, 1])
    assert np.all(np.isfinite(distances))
    assert set(nearest_sources) <= {"environment", "self"}


def test_same_seed_reproduces_the_same_dataset(
    loaded_scene: tuple[int, tuple[int, ...], int],
) -> None:
    """같은 seed이면 관절각, 거리와 nearest source가 모두 동일하다."""
    panda_body_id, obstacle_body_ids, physics_client_id = loaded_scene
    first_dataset = generate_uniform_panda_7dof_dataset(
        num_samples=4,
        panda_body_id=panda_body_id,
        obstacle_body_ids=obstacle_body_ids,
        physics_client_id=physics_client_id,
        seed=42,
    )
    second_dataset = generate_uniform_panda_7dof_dataset(
        num_samples=4,
        panda_body_id=panda_body_id,
        obstacle_body_ids=obstacle_body_ids,
        physics_client_id=physics_client_id,
        seed=42,
    )

    for first_array, second_array in zip(
        first_dataset,
        second_dataset,
        strict=True,
    ):
        np.testing.assert_array_equal(first_array, second_array)


def test_extracted_sampler_preserves_existing_uniform_joint_angles(
    loaded_scene: tuple[int, tuple[int, ...], int],
) -> None:
    """분리한 sampler가 기존 generator와 같은 관절각 순서를 만든다."""
    panda_body_id, obstacle_body_ids, physics_client_id = loaded_scene
    joint_limits = get_panda_arm_joint_limits(
        panda_body_id,
        physics_client_id,
    )
    sampled_joint_angles = sample_uniform_panda_7dof_joint_angles(
        num_samples=5,
        joint_limits=joint_limits,
        seed=23,
    )
    generated_joint_angles, _, _ = generate_uniform_panda_7dof_dataset(
        num_samples=5,
        panda_body_id=panda_body_id,
        obstacle_body_ids=obstacle_body_ids,
        physics_client_id=physics_client_id,
        seed=23,
    )

    np.testing.assert_array_equal(
        sampled_joint_angles,
        generated_joint_angles,
    )


def test_batch_matches_existing_combined_ground_truth(
    loaded_scene: tuple[int, tuple[int, ...], int],
) -> None:
    """Batch 각 행이 기존 통합 GT 거리와 출처에 일치한다."""
    panda_body_id, obstacle_body_ids, physics_client_id = loaded_scene
    joint_angles = np.asarray(
        [
            DEFAULT_PANDA_ARM_CONFIGURATION,
            PANDA_WORKBENCH_COLLISION_CONFIGURATION,
        ],
        dtype=float,
    )

    distances, nearest_sources = calculate_panda_7dof_collision_batch(
        joint_angles,
        panda_body_id,
        obstacle_body_ids,
        physics_client_id,
    )

    expected_distances = []
    expected_sources = []
    for joint_angle in joint_angles:
        reset_panda_arm_configuration(
            panda_body_id,
            joint_angle,
            physics_client_id,
        )
        closest_point = closest_panda_collision(
            panda_body_id,
            obstacle_body_ids,
            physics_client_id,
        )
        expected_distances.append(closest_point.distance)
        expected_sources.append(closest_point.source)

    np.testing.assert_allclose(distances[:, 0], expected_distances)
    np.testing.assert_array_equal(nearest_sources, expected_sources)


@pytest.mark.parametrize(
    ("num_samples", "error_type", "message"),
    [
        (True, TypeError, "must be an integer"),
        (1.5, TypeError, "must be an integer"),
        (0, ValueError, "must be positive"),
        (-1, ValueError, "must be positive"),
    ],
)
def test_invalid_sample_counts_are_rejected(
    loaded_scene: tuple[int, tuple[int, ...], int],
    num_samples: object,
    error_type: type[Exception],
    message: str,
) -> None:
    """양의 정수가 아닌 데이터 개수는 샘플링 전에 거부한다."""
    panda_body_id, obstacle_body_ids, physics_client_id = loaded_scene

    with pytest.raises(error_type, match=message):
        generate_uniform_panda_7dof_dataset(
            num_samples=num_samples,  # type: ignore[arg-type]
            panda_body_id=panda_body_id,
            obstacle_body_ids=obstacle_body_ids,
            physics_client_id=physics_client_id,
            seed=0,
        )


@pytest.mark.parametrize(
    ("joint_angles", "message"),
    [
        (np.zeros(7), "must have shape"),
        (np.empty((0, 7)), "must contain at least one sample"),
        (np.zeros((2, 6)), "must have shape"),
        (
            np.asarray([[0.0, 0.0, 0.0, np.nan, 0.0, 0.0, 0.0]]),
            "must contain only finite values",
        ),
    ],
)
def test_invalid_joint_angle_batches_are_rejected(
    loaded_scene: tuple[int, tuple[int, ...], int],
    joint_angles: np.ndarray,
    message: str,
) -> None:
    """Batch 관절각의 차원, 표본 수와 유한성을 검사한다."""
    panda_body_id, obstacle_body_ids, physics_client_id = loaded_scene

    with pytest.raises(ValueError, match=message):
        calculate_panda_7dof_collision_batch(
            joint_angles,
            panda_body_id,
            obstacle_body_ids,
            physics_client_id,
        )
