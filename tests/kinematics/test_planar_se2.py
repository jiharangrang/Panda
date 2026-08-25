"""평면 직렬 로봇의 링크 SE(2) 자세와 flatten 표현 테스트."""

import numpy as np
import pytest
import torch

from snu_alcd.kinematics.planar_se2 import (
    flatten_link_se2_poses,
    link_se2_poses,
)


def test_straight_two_link_robot_uses_link_center_frames() -> None:
    """두 관절각이 0이면 두 링크 중심 프레임이 x축 위에 놓인다."""
    poses = link_se2_poses(
        joint_angles=torch.tensor([0.0, 0.0], dtype=torch.float64),
        link_lengths=[1.0, 0.5],
    )

    expected = torch.tensor(
        [
            [
                [1.0, 0.0, 0.5],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            [
                [1.0, 0.0, 1.25],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
        ],
        dtype=torch.float64,
    )

    torch.testing.assert_close(poses, expected, atol=1e-12, rtol=0.0)


def test_second_link_orientation_uses_cumulative_joint_angle() -> None:
    """두 번째 링크는 q1과 q2를 합한 방향을 사용한다."""
    poses = link_se2_poses(
        joint_angles=torch.tensor(
            [0.0, np.pi / 2.0],
            dtype=torch.float64,
        ),
        link_lengths=[1.0, 0.5],
    )

    expected_second_pose = torch.tensor(
        [
            [0.0, -1.0, 1.0],
            [1.0, 0.0, 0.25],
            [0.0, 0.0, 1.0],
        ],
        dtype=torch.float64,
    )

    torch.testing.assert_close(
        poses[1],
        expected_second_pose,
        atol=1e-12,
        rtol=0.0,
    )


def test_batch_shapes_generalize_to_three_planar_links() -> None:
    """같은 함수가 batch와 2개보다 많은 평면 링크를 처리한다."""
    joint_angles = torch.zeros((4, 3), dtype=torch.float32)

    poses = link_se2_poses(joint_angles, link_lengths=[1.0, 0.7, 0.4])
    features = flatten_link_se2_poses(poses)

    assert poses.shape == (4, 3, 3, 3)
    assert features.shape == (4, 18)


def test_flatten_excludes_constant_homogeneous_row() -> None:
    """2R 자세는 논문 방식대로 18차원이 아니라 12차원으로 펼쳐진다."""
    poses = link_se2_poses(
        joint_angles=torch.tensor([0.0, 0.0]),
        link_lengths=[1.0, 0.5],
    )

    features = flatten_link_se2_poses(poses)
    expected = torch.tensor(
        [
            1.0,
            0.0,
            0.5,
            0.0,
            1.0,
            0.0,
            1.0,
            0.0,
            1.25,
            0.0,
            1.0,
            0.0,
        ]
    )

    assert features.shape == (12,)
    torch.testing.assert_close(features, expected)


def test_rotation_blocks_are_valid_planar_rotation_matrices() -> None:
    """모든 링크 회전행렬은 직교행렬이고 행렬식이 1이다."""
    poses = link_se2_poses(
        joint_angles=torch.tensor(
            [[0.2, -0.7], [1.1, 0.4]],
            dtype=torch.float64,
        ),
        link_lengths=[1.0, 0.5],
    )
    rotations = poses[..., :2, :2]
    products = rotations.transpose(-1, -2) @ rotations
    identities = torch.eye(2, dtype=torch.float64).expand_as(products)

    torch.testing.assert_close(products, identities, atol=1e-12, rtol=0.0)
    torch.testing.assert_close(
        torch.linalg.det(rotations),
        torch.ones((2, 2), dtype=torch.float64),
        atol=1e-12,
        rtol=0.0,
    )


def test_flattened_features_remain_differentiable_by_joint_angles() -> None:
    """예측거리의 관절각 미분에 쓸 수 있도록 autograd 연결을 유지한다."""
    joint_angles = torch.tensor(
        [[0.2, -0.4], [0.7, 0.3]],
        dtype=torch.float64,
        requires_grad=True,
    )

    features = flatten_link_se2_poses(
        link_se2_poses(joint_angles, link_lengths=[1.0, 0.5])
    )
    features.sum().backward()

    assert joint_angles.grad is not None
    assert joint_angles.grad.shape == joint_angles.shape
    assert torch.isfinite(joint_angles.grad).all()


@pytest.mark.parametrize(
    ("joint_angles", "link_lengths", "error_message"),
    [
        (torch.zeros((2, 2, 1)), [1.0], "joint_angles must have shape"),
        (torch.zeros(2), [1.0], "one length for each joint angle"),
        (torch.zeros(2), [1.0, 0.0], "link_lengths must be positive"),
        (
            torch.tensor([0.0, float("nan")]),
            [1.0, 0.5],
            "joint_angles must contain only finite values",
        ),
    ],
)
def test_invalid_inputs_are_rejected(
    joint_angles: torch.Tensor,
    link_lengths: list[float],
    error_message: str,
) -> None:
    """잘못된 입력은 모호한 자세를 계산하지 않고 명확히 거부한다."""
    with pytest.raises(ValueError, match=error_message):
        link_se2_poses(joint_angles, link_lengths)
