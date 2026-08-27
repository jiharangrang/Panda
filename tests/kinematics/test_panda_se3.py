"""Panda 링크 SE(3) 자세의 신경망 입력 표현 테스트."""

import pytest
import torch

from snu_alcd.kinematics.panda_7dof import panda_link_transforms
from snu_alcd.kinematics.panda_se3 import (
    _panda_link_se3_features_from_trusted_batch,
    flatten_link_se3_poses,
    panda_link_se3_features,
)
from snu_alcd.simulation.panda_model import DEFAULT_PANDA_ARM_CONFIGURATION


def test_single_and_batch_feature_shapes() -> None:
    """Panda의 7개 링크는 링크당 12개씩 총 84개 특징을 만든다."""
    single_angles = torch.tensor(
        DEFAULT_PANDA_ARM_CONFIGURATION,
        dtype=torch.float64,
    )
    batch_angles = torch.stack((single_angles, torch.zeros_like(single_angles)))

    assert panda_link_se3_features(single_angles).shape == (84,)
    assert panda_link_se3_features(batch_angles).shape == (2, 84)


def test_flatten_excludes_constant_homogeneous_row() -> None:
    """각 4x4 자세에서 고정 마지막 행을 제외한 3x4 부분만 펼친다."""
    poses = torch.tensor(
        [
            [
                [1.0, 0.0, 0.0, 0.1],
                [0.0, 1.0, 0.0, 0.2],
                [0.0, 0.0, 1.0, 0.3],
                [0.0, 0.0, 0.0, 1.0],
            ],
            [
                [0.0, -1.0, 0.0, 0.4],
                [1.0, 0.0, 0.0, 0.5],
                [0.0, 0.0, 1.0, 0.6],
                [0.0, 0.0, 0.0, 1.0],
            ],
        ],
        dtype=torch.float64,
    )

    features = flatten_link_se3_poses(poses)
    expected = poses[:, :3, :].reshape(-1)

    assert features.shape == (24,)
    torch.testing.assert_close(features, expected)


def test_feature_wrapper_reuses_panda_forward_kinematics() -> None:
    """통합 함수가 기존 순기구학 결과를 링크 순서대로 그대로 펼친다."""
    joint_angles = torch.tensor(
        DEFAULT_PANDA_ARM_CONFIGURATION,
        dtype=torch.float64,
    )
    expected = panda_link_transforms(joint_angles)[:, :3, :].reshape(-1)

    actual = panda_link_se3_features(joint_angles)

    torch.testing.assert_close(actual, expected)


def test_trusted_batch_path_matches_public_validated_features() -> None:
    """컴파일용 빠른 경로도 공개 검증 경로와 같은 특징을 만든다."""
    joint_angles = torch.tensor(
        [
            DEFAULT_PANDA_ARM_CONFIGURATION,
            [0.2, -0.2, 0.1, -1.5, -0.1, 1.7, 0.4],
        ],
        dtype=torch.float64,
    )

    expected = panda_link_se3_features(joint_angles)
    actual = _panda_link_se3_features_from_trusted_batch(joint_angles)

    torch.testing.assert_close(actual, expected)


def test_batch_preserves_dtype_and_device() -> None:
    """특징 변환은 입력 관절각의 dtype과 device를 바꾸지 않는다."""
    joint_angles = torch.zeros((3, 7), dtype=torch.float64)

    features = panda_link_se3_features(joint_angles)

    assert features.dtype == joint_angles.dtype
    assert features.device == joint_angles.device


def test_flattened_features_preserve_joint_angle_gradients() -> None:
    """SE(3) 특징에서 7개 관절각으로 autograd 연결이 유지된다."""
    joint_angles = torch.tensor(
        [DEFAULT_PANDA_ARM_CONFIGURATION],
        dtype=torch.float64,
        requires_grad=True,
    )
    features = panda_link_se3_features(joint_angles)
    weights = torch.linspace(
        0.1,
        1.0,
        features.numel(),
        dtype=features.dtype,
    ).reshape_as(features)

    torch.sum(features * weights).backward()

    assert joint_angles.grad is not None
    assert joint_angles.grad.shape == (1, 7)
    assert torch.isfinite(joint_angles.grad).all()
    assert torch.all(torch.abs(joint_angles.grad) > 0.0)


@pytest.mark.parametrize(
    ("invalid_poses", "expected_exception", "error_message"),
    [
        ([torch.eye(4)], TypeError, "must be a torch.Tensor"),
        (torch.zeros((7, 3, 3)), ValueError, "must have shape"),
        (torch.zeros((0, 4, 4)), ValueError, "at least one link pose"),
        (
            torch.zeros((7, 4, 4), dtype=torch.int64),
            TypeError,
            "floating-point dtype",
        ),
        (
            torch.full((7, 4, 4), float("nan")),
            ValueError,
            "only finite values",
        ),
    ],
)
def test_flatten_rejects_invalid_inputs(
    invalid_poses: object,
    expected_exception: type[Exception],
    error_message: str,
) -> None:
    """모호하거나 계산할 수 없는 자세 입력을 명시적으로 거부한다."""
    with pytest.raises(expected_exception, match=error_message):
        flatten_link_se3_poses(invalid_poses)  # type: ignore[arg-type]
