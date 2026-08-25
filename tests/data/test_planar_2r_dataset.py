"""평면 2R uniform collision-distance 데이터 생성 테스트."""

import numpy as np
import pytest

from snu_alcd.collision.planar_circle import (
    CircleObstacle,
    minimum_collision_distance,
)
from snu_alcd.data.planar_2r import (
    calculate_planar_2r_distances,
    generate_uniform_planar_2r_dataset,
)
from snu_alcd.kinematics.planar_2r import forward_kinematics


LINK_LENGTHS = np.array([1.0, 0.8])
OBSTACLES = [
    CircleObstacle(center=(-0.25, -1.0), radius=0.5),
    CircleObstacle(center=(0.5, 1.0), radius=0.25),
]


def test_dataset_has_requested_matrix_shapes_and_ranges() -> None:
    """입력은 N x 2, 정답은 N x 1이고 관절각은 지정 범위 안에 있다."""
    joint_angles, distances = generate_uniform_planar_2r_dataset(
        num_samples=20,
        link_lengths=LINK_LENGTHS,
        obstacles=OBSTACLES,
        seed=7,
    )

    assert joint_angles.shape == (20, 2)
    assert distances.shape == (20, 1)
    assert joint_angles.dtype == np.float64
    assert distances.dtype == np.float64
    assert np.all(joint_angles >= 0.0)
    assert np.all(joint_angles <= 2.0 * np.pi)
    assert np.all(np.isfinite(distances))


def test_same_seed_reproduces_the_same_dataset() -> None:
    """같은 seed를 사용하면 관절각과 거리 정답이 모두 동일하다."""
    first_angles, first_distances = generate_uniform_planar_2r_dataset(
        num_samples=10,
        link_lengths=LINK_LENGTHS,
        obstacles=OBSTACLES,
        seed=42,
    )
    second_angles, second_distances = generate_uniform_planar_2r_dataset(
        num_samples=10,
        link_lengths=LINK_LENGTHS,
        obstacles=OBSTACLES,
        seed=42,
    )

    np.testing.assert_array_equal(first_angles, second_angles)
    np.testing.assert_array_equal(first_distances, second_distances)


def test_each_target_matches_the_existing_ground_truth_distance() -> None:
    """생성된 각 정답은 기존 순기구학과 최소거리 계산 결과와 같다."""
    joint_angles, distances = generate_uniform_planar_2r_dataset(
        num_samples=5,
        link_lengths=LINK_LENGTHS,
        obstacles=OBSTACLES,
        seed=123,
    )

    expected_distances = []
    for joint_angle in joint_angles:
        joint_positions = forward_kinematics(
            joint_angles=joint_angle,
            link_lengths=LINK_LENGTHS,
        )
        expected_distances.append(
            minimum_collision_distance(
                joint_positions=joint_positions,
                obstacles=OBSTACLES,
            )
        )

    np.testing.assert_allclose(
        distances[:, 0],
        expected_distances,
        atol=1e-12,
    )


def test_batch_distances_match_individual_ground_truth_calculations() -> None:
    """Batch 함수의 각 행은 기존 FK와 최소거리 계산 결과와 같다."""
    joint_angles = np.array(
        [
            [0.0, 0.0],
            [0.5 * np.pi, 0.25 * np.pi],
            [np.pi, 1.5 * np.pi],
        ]
    )

    batch_distances = calculate_planar_2r_distances(
        joint_angles=joint_angles,
        link_lengths=LINK_LENGTHS,
        obstacles=OBSTACLES,
    )

    expected_distances = []
    for joint_angle in joint_angles:
        joint_positions = forward_kinematics(
            joint_angles=joint_angle,
            link_lengths=LINK_LENGTHS,
        )
        expected_distances.append(
            minimum_collision_distance(
                joint_positions=joint_positions,
                obstacles=OBSTACLES,
            )
        )

    assert batch_distances.shape == (3, 1)
    assert batch_distances.dtype == np.float64
    np.testing.assert_allclose(
        batch_distances[:, 0],
        expected_distances,
        atol=1e-12,
    )


@pytest.mark.parametrize(
    ("joint_angles", "message"),
    [
        (np.array([0.0, 0.0]), "must have shape"),
        (np.empty((0, 2)), "must contain at least one sample"),
        (np.array([[0.0, np.nan]]), "must contain only finite values"),
    ],
)
def test_invalid_joint_angle_batches_are_rejected(
    joint_angles: np.ndarray,
    message: str,
) -> None:
    """Batch 관절각의 차원, 개수와 유한성을 검사한다."""
    with pytest.raises(ValueError, match=message):
        calculate_planar_2r_distances(
            joint_angles=joint_angles,
            link_lengths=LINK_LENGTHS,
            obstacles=OBSTACLES,
        )
