"""평면 capsule 링크와 원형 장애물의 signed distance 테스트."""

import numpy as np

from snu_alcd.collision.planar_circle import (
    DEFAULT_LINK_RADIUS,
    CircleObstacle,
    link_circle_signed_distance,
    minimum_collision_distance,
    pairwise_collision_distances,
)
from snu_alcd.kinematics.planar_2r import forward_kinematics


def test_requested_environment_has_positive_clearance() -> None:
    """지정한 장애물과 현재 예제 자세 사이에 양의 여유가 남는다."""
    joint_positions = forward_kinematics(
        joint_angles=np.deg2rad([30.0, 60.0]),
        link_lengths=[1.0, 0.8],
    )
    obstacle = CircleObstacle(center=(0.5, 1.0), radius=0.25)

    distances = pairwise_collision_distances(
        joint_positions=joint_positions,
        obstacles=[obstacle],
    )
    minimum_distance = minimum_collision_distance(
        joint_positions=joint_positions,
        obstacles=[obstacle],
    )

    expected = np.array(
        [
            [np.sqrt(3.0) / 2.0 - 0.55],
            [np.sqrt(3.0) / 2.0 - 0.80],
        ]
    )
    np.testing.assert_allclose(distances, expected, atol=1e-12)
    np.testing.assert_allclose(minimum_distance, expected.min(), atol=1e-12)
    assert minimum_distance > 0.0


def test_separated_link_has_positive_signed_distance() -> None:
    """링크와 장애물 표면이 떨어져 있으면 거리가 양수이다."""
    obstacle = CircleObstacle(center=(0.5, 0.5), radius=0.25)

    distance = link_circle_signed_distance(
        segment_start=[0.0, 0.0],
        segment_end=[1.0, 0.0],
        obstacle=obstacle,
    )

    np.testing.assert_allclose(distance, 0.20, atol=1e-12)
    assert distance > 0.0


def test_touching_link_has_zero_signed_distance() -> None:
    """링크와 장애물 표면이 접하면 거리가 0이다."""
    obstacle = CircleObstacle(center=(0.5, 0.30), radius=0.25)

    distance = link_circle_signed_distance(
        segment_start=[0.0, 0.0],
        segment_end=[1.0, 0.0],
        obstacle=obstacle,
    )

    np.testing.assert_allclose(distance, 0.0, atol=1e-12)


def test_overlapping_link_has_negative_signed_distance() -> None:
    """링크와 장애물 내부가 겹치면 거리가 음수이다."""
    obstacle = CircleObstacle(center=(0.5, 0.20), radius=0.25)

    distance = link_circle_signed_distance(
        segment_start=[0.0, 0.0],
        segment_end=[1.0, 0.0],
        obstacle=obstacle,
    )

    np.testing.assert_allclose(distance, -0.10, atol=1e-12)
    assert distance < 0.0


def test_multiple_obstacles_produce_a_pairwise_distance_matrix() -> None:
    """두 링크와 두 장애물의 모든 거리와 전체 최솟값을 계산한다."""
    joint_positions = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [2.0, 0.0],
        ]
    )
    obstacles = [
        CircleObstacle(center=(0.5, 0.5), radius=0.10),
        CircleObstacle(center=(1.5, 0.2), radius=0.05),
    ]

    distances = pairwise_collision_distances(
        joint_positions=joint_positions,
        obstacles=obstacles,
        link_radius=DEFAULT_LINK_RADIUS,
    )
    minimum_distance = minimum_collision_distance(
        joint_positions=joint_positions,
        obstacles=obstacles,
        link_radius=DEFAULT_LINK_RADIUS,
    )

    expected = np.array(
        [
            [0.35, np.hypot(0.5, 0.2) - 0.10],
            [np.hypot(0.5, 0.5) - 0.15, 0.10],
        ]
    )
    np.testing.assert_allclose(distances, expected, atol=1e-12)
    np.testing.assert_allclose(minimum_distance, 0.10, atol=1e-12)
