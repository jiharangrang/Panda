"""손으로 계산한 값과 2R 순기구학 결과를 비교하는 테스트."""

import numpy as np

from snu_alcd.kinematics.planar_2r import forward_kinematics


def test_both_links_point_right() -> None:
    """두 각도가 0이면 두 링크가 x축 양의 방향을 향한다."""
    positions = forward_kinematics(
        joint_angles=[0.0, 0.0],
        link_lengths=[1.0, 0.5],
    )

    expected = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [1.5, 0.0],
        ]
    )

    np.testing.assert_allclose(positions, expected, atol=1e-12)


def test_both_links_point_up() -> None:
    """첫 관절이 90도이면 펴진 로봇이 위쪽을 향한다."""
    positions = forward_kinematics(
        joint_angles=[np.pi / 2.0, 0.0],
        link_lengths=[1.0, 0.5],
    )

    expected = np.array(
        [
            [0.0, 0.0],
            [0.0, 1.0],
            [0.0, 1.5],
        ]
    )

    np.testing.assert_allclose(positions, expected, atol=1e-12)


def test_second_joint_angle_is_relative_to_first_link() -> None:
    """두 번째 링크 방향에는 두 관절각의 합이 사용된다."""
    positions = forward_kinematics(
        joint_angles=[0.0, np.pi / 2.0],
        link_lengths=[1.0, 0.5],
    )

    expected = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 0.5],
        ]
    )

    np.testing.assert_allclose(positions, expected, atol=1e-12)
