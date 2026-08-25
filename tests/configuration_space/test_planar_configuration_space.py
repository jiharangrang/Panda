"""평면 2R configuration-space 충돌 지도 계산 테스트."""

import numpy as np

from snu_alcd.collision.planar_circle import (
    CircleObstacle,
    pairwise_collision_distances,
)
from snu_alcd.configuration_space.planar_2r import (
    compute_obstacle_collision_masks,
)
from snu_alcd.kinematics.planar_2r import forward_kinematics


OBSTACLES = [
    CircleObstacle(center=(-0.25, -1.0), radius=0.5),
    CircleObstacle(center=(0.5, 1.0), radius=0.25),
]


def test_map_shape_keeps_obstacle_q2_q1_axis_order() -> None:
    """반환 배열의 축은 장애물, q2, q1 순서이다."""
    collision_masks = compute_obstacle_collision_masks(
        q1_values=np.deg2rad([0.0, 90.0, 180.0]),
        q2_values=np.deg2rad([0.0, 120.0]),
        link_lengths=[1.0, 0.8],
        obstacles=OBSTACLES,
    )

    assert collision_masks.shape == (2, 2, 3)
    assert collision_masks.dtype == np.bool_


def test_map_value_matches_direct_collision_calculation() -> None:
    """지도 한 점의 결과가 기존 링크-원 거리 계산과 일치한다."""
    q1 = np.deg2rad(30.0)
    q2 = np.deg2rad(60.0)
    collision_masks = compute_obstacle_collision_masks(
        q1_values=[q1],
        q2_values=[q2],
        link_lengths=[1.0, 0.8],
        obstacles=OBSTACLES,
    )

    joint_positions = forward_kinematics(
        joint_angles=[q1, q2],
        link_lengths=[1.0, 0.8],
    )
    distances = pairwise_collision_distances(joint_positions, OBSTACLES)
    expected = np.any(distances <= 0.0, axis=0)

    np.testing.assert_array_equal(collision_masks[:, 0, 0], expected)


def test_zero_and_two_pi_have_identical_collision_states() -> None:
    """0과 2pi는 같은 로봇 자세이므로 충돌 결과도 같다."""
    angle_values = np.array([0.0, np.pi / 2.0, 2.0 * np.pi])
    collision_masks = compute_obstacle_collision_masks(
        q1_values=angle_values,
        q2_values=angle_values,
        link_lengths=[1.0, 0.8],
        obstacles=OBSTACLES,
    )

    np.testing.assert_array_equal(
        collision_masks[:, :, 0],
        collision_masks[:, :, -1],
    )
    np.testing.assert_array_equal(
        collision_masks[:, 0, :],
        collision_masks[:, -1, :],
    )
