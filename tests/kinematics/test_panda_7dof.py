"""PyTorch Panda 7자유도 순기구학 테스트."""

from collections.abc import Iterator

import numpy as np
import pybullet as pybullet
import pytest
import torch

from snu_alcd.kinematics.panda_7dof import panda_link_transforms
from snu_alcd.simulation.panda_model import (
    DEFAULT_PANDA_ARM_CONFIGURATION,
    connect_pybullet,
    get_panda_arm_joint_limits,
    get_panda_link_world_transforms,
    load_panda,
    reset_panda_arm_configuration,
)


@pytest.fixture
def loaded_panda() -> Iterator[tuple[int, int]]:
    """독립된 DIRECT client와 고정 베이스 Panda body를 제공한다."""
    physics_client_id = connect_pybullet(gui=False)
    body_id = load_panda(physics_client_id)
    yield body_id, physics_client_id
    if pybullet.isConnected(physics_client_id):
        pybullet.disconnect(physicsClientId=physics_client_id)


def test_single_and_batch_input_shapes() -> None:
    """단일·batch 관절각이 링크별 동차변환행렬 형태를 반환한다."""
    single_angles = torch.tensor(
        DEFAULT_PANDA_ARM_CONFIGURATION,
        dtype=torch.float64,
    )
    batch_angles = torch.stack((single_angles, torch.zeros_like(single_angles)))

    assert panda_link_transforms(single_angles).shape == (7, 4, 4)
    assert panda_link_transforms(batch_angles).shape == (2, 7, 4, 4)


def test_first_link_transform_at_zero_configuration() -> None:
    """첫 관절이 0이면 link1은 베이스 위 0.333 m에 놓인다."""
    transforms = panda_link_transforms(torch.zeros(7, dtype=torch.float64))
    expected_first_transform = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.333],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=torch.float64,
    )

    torch.testing.assert_close(transforms[0], expected_first_transform)


def test_transforms_are_valid_homogeneous_rigid_transforms() -> None:
    """모든 링크 회전행렬이 직교이고 행렬식이 1이다."""
    joint_angles = torch.tensor(
        DEFAULT_PANDA_ARM_CONFIGURATION,
        dtype=torch.float64,
    )
    transforms = panda_link_transforms(joint_angles)
    rotations = transforms[:, :3, :3]
    identity = torch.eye(3, dtype=torch.float64).expand(7, -1, -1)
    expected_last_rows = torch.tensor(
        [0.0, 0.0, 0.0, 1.0],
        dtype=torch.float64,
    ).expand(7, -1)

    torch.testing.assert_close(
        rotations.transpose(-1, -2) @ rotations,
        identity,
    )
    torch.testing.assert_close(
        torch.linalg.det(rotations),
        torch.ones(7, dtype=torch.float64),
    )
    torch.testing.assert_close(transforms[:, 3, :], expected_last_rows)


def test_torch_forward_kinematics_matches_pybullet_for_home_configuration(
    loaded_panda: tuple[int, int],
) -> None:
    """기본 자세의 7개 link frame이 PyBullet 기준값과 일치한다."""
    body_id, physics_client_id = loaded_panda
    reset_panda_arm_configuration(
        body_id,
        DEFAULT_PANDA_ARM_CONFIGURATION,
        physics_client_id,
    )
    expected = get_panda_link_world_transforms(body_id, physics_client_id)
    actual = (
        panda_link_transforms(
            torch.tensor(DEFAULT_PANDA_ARM_CONFIGURATION, dtype=torch.float64)
        )
        .detach()
        .numpy()
    )

    np.testing.assert_allclose(actual, expected, atol=1.0e-6)


def test_batch_forward_kinematics_matches_pybullet_for_random_configurations(
    loaded_panda: tuple[int, int],
) -> None:
    """관절 한계 안의 임의 batch도 PyBullet link frame과 일치한다."""
    body_id, physics_client_id = loaded_panda
    limits = get_panda_arm_joint_limits(body_id, physics_client_id)
    random_generator = np.random.default_rng(0)
    joint_angle_batch = random_generator.uniform(
        low=limits[:, 0],
        high=limits[:, 1],
        size=(5, 7),
    )
    actual_batch = (
        panda_link_transforms(
            torch.tensor(joint_angle_batch, dtype=torch.float64)
        )
        .detach()
        .numpy()
    )

    expected_batch = []
    for joint_angles in joint_angle_batch:
        reset_panda_arm_configuration(
            body_id,
            joint_angles,
            physics_client_id,
        )
        expected_batch.append(
            get_panda_link_world_transforms(body_id, physics_client_id)
        )

    np.testing.assert_allclose(
        actual_batch,
        np.asarray(expected_batch),
        atol=1.0e-6,
    )


def test_forward_kinematics_preserves_joint_angle_gradients() -> None:
    """링크 자세의 scalar 함수에서 7개 관절각으로 gradient가 흐른다."""
    joint_angles = torch.tensor(
        DEFAULT_PANDA_ARM_CONFIGURATION,
        dtype=torch.float64,
        requires_grad=True,
    )
    transforms = panda_link_transforms(joint_angles)
    weights = torch.linspace(
        0.1,
        1.0,
        transforms.numel(),
        dtype=transforms.dtype,
    ).reshape_as(transforms)

    torch.sum(transforms * weights).backward()

    assert joint_angles.grad is not None
    assert joint_angles.grad.shape == (7,)
    assert torch.isfinite(joint_angles.grad).all()
    assert torch.all(torch.abs(joint_angles.grad) > 0.0)


@pytest.mark.parametrize(
    ("invalid_angles", "expected_exception"),
    [
        ([0.0] * 7, TypeError),
        (torch.zeros(6), ValueError),
        (torch.zeros(1, 1, 7), ValueError),
        (torch.zeros(0, 7), ValueError),
        (torch.zeros(7, dtype=torch.int64), TypeError),
        (
            torch.tensor(
                [0.0, 0.0, 0.0, 0.0, 0.0, float("nan"), 0.0]
            ),
            ValueError,
        ),
    ],
)
def test_forward_kinematics_rejects_invalid_inputs(
    invalid_angles: object,
    expected_exception: type[Exception],
) -> None:
    """Tensor 계약을 벗어난 형태·dtype·값을 명시적으로 거부한다."""
    with pytest.raises(expected_exception):
        panda_link_transforms(invalid_angles)  # type: ignore[arg-type]


def test_pybullet_reference_transforms_have_expected_shape(
    loaded_panda: tuple[int, int],
) -> None:
    """PyBullet 기준 함수도 7개 URDF link frame 행렬을 반환한다."""
    body_id, physics_client_id = loaded_panda
    transforms = get_panda_link_world_transforms(body_id, physics_client_id)

    assert transforms.shape == (7, 4, 4)
    np.testing.assert_allclose(
        transforms[:, 3, :],
        np.broadcast_to(np.asarray([0.0, 0.0, 0.0, 1.0]), (7, 4)),
    )
