"""PyTorch로 계산하는 Franka Emika Panda 7자유도 순기구학."""

import torch
from torch import Tensor


PANDA_ARM_DOF = 7

# Vendored panda.urdf의 panda_joint1 ... panda_joint7 origin xyz/rpy 값이다.
_PANDA_JOINT_ORIGIN_XYZ = (
    (0.0, 0.0, 0.333),
    (0.0, 0.0, 0.0),
    (0.0, -0.316, 0.0),
    (0.0825, 0.0, 0.0),
    (-0.0825, 0.384, 0.0),
    (0.0, 0.0, 0.0),
    (0.088, 0.0, 0.0),
)
_PANDA_JOINT_ORIGIN_RPY = (
    (0.0, 0.0, 0.0),
    (-1.57079632679, 0.0, 0.0),
    (1.57079632679, 0.0, 0.0),
    (1.57079632679, 0.0, 0.0),
    (-1.57079632679, 0.0, 0.0),
    (1.57079632679, 0.0, 0.0),
    (1.57079632679, 0.0, 0.0),
)


def _validated_joint_angles(joint_angles: Tensor) -> tuple[Tensor, bool]:
    """관절각을 검증하고 ``(batch_size, 7)`` 형태로 통일한다."""
    if not isinstance(joint_angles, Tensor):
        raise TypeError("joint_angles must be a torch.Tensor")
    if joint_angles.ndim not in (1, 2):
        raise ValueError(
            "joint_angles must have shape (7,) or (batch_size, 7)"
        )
    if joint_angles.shape[-1] != PANDA_ARM_DOF:
        raise ValueError(
            "joint_angles must have shape (7,) or (batch_size, 7)"
        )
    if joint_angles.ndim == 2 and joint_angles.shape[0] == 0:
        raise ValueError("joint_angles batch must contain at least one sample")
    if not joint_angles.is_floating_point():
        raise TypeError("joint_angles must have a floating-point dtype")
    if not torch.isfinite(joint_angles).all().item():
        raise ValueError("joint_angles must contain only finite values")

    is_single_configuration = joint_angles.ndim == 1
    if is_single_configuration:
        return joint_angles.unsqueeze(0), True

    return joint_angles, False


def _rpy_rotation_matrices(rpy_angles: Tensor) -> Tensor:
    """URDF의 roll-pitch-yaw를 ``Rz(yaw) Ry(pitch) Rx(roll)``로 바꾼다."""
    rolls, pitches, yaws = rpy_angles.unbind(dim=-1)
    cos_roll = torch.cos(rolls)
    sin_roll = torch.sin(rolls)
    cos_pitch = torch.cos(pitches)
    sin_pitch = torch.sin(pitches)
    cos_yaw = torch.cos(yaws)
    sin_yaw = torch.sin(yaws)

    first_rows = torch.stack(
        (
            cos_yaw * cos_pitch,
            cos_yaw * sin_pitch * sin_roll - sin_yaw * cos_roll,
            cos_yaw * sin_pitch * cos_roll + sin_yaw * sin_roll,
        ),
        dim=-1,
    )
    second_rows = torch.stack(
        (
            sin_yaw * cos_pitch,
            sin_yaw * sin_pitch * sin_roll + cos_yaw * cos_roll,
            sin_yaw * sin_pitch * cos_roll - cos_yaw * sin_roll,
        ),
        dim=-1,
    )
    third_rows = torch.stack(
        (
            -sin_pitch,
            cos_pitch * sin_roll,
            cos_pitch * cos_roll,
        ),
        dim=-1,
    )
    return torch.stack((first_rows, second_rows, third_rows), dim=-2)


def _fixed_joint_origin_transforms(*, reference: Tensor) -> Tensor:
    """URDF의 고정 joint-origin 변환행렬 7개를 dtype/device에 맞춰 만든다."""
    translations = reference.new_tensor(_PANDA_JOINT_ORIGIN_XYZ)
    rpy_angles = reference.new_tensor(_PANDA_JOINT_ORIGIN_RPY)
    rotations = _rpy_rotation_matrices(rpy_angles)

    transforms = torch.eye(
        4,
        dtype=reference.dtype,
        device=reference.device,
    ).repeat(PANDA_ARM_DOF, 1, 1)
    transforms[:, :3, :3] = rotations
    transforms[:, :3, 3] = translations
    return transforms


def _revolute_z_transforms(joint_angles: Tensor) -> Tensor:
    """각 관절각에 대한 로컬 z축 회전 동차변환행렬을 만든다."""
    cosines = torch.cos(joint_angles)
    sines = torch.sin(joint_angles)
    zeros = torch.zeros_like(cosines)
    ones = torch.ones_like(cosines)

    first_rows = torch.stack((cosines, -sines, zeros, zeros), dim=-1)
    second_rows = torch.stack((sines, cosines, zeros, zeros), dim=-1)
    third_rows = torch.stack((zeros, zeros, ones, zeros), dim=-1)
    fourth_rows = torch.stack((zeros, zeros, zeros, ones), dim=-1)
    return torch.stack(
        (first_rows, second_rows, third_rows, fourth_rows),
        dim=-2,
    )


def _panda_link_transforms_from_trusted_batch(batched_angles: Tensor) -> Tensor:
    """검증된 ``(B, 7)`` batch의 링크 자세를 동기화 없이 계산한다."""
    fixed_origins = _fixed_joint_origin_transforms(reference=batched_angles)
    joint_rotations = _revolute_z_transforms(batched_angles)
    batch_size = batched_angles.shape[0]

    current_transform = torch.eye(
        4,
        dtype=batched_angles.dtype,
        device=batched_angles.device,
    ).expand(batch_size, -1, -1)
    link_transforms: list[Tensor] = []

    for joint_index in range(PANDA_ARM_DOF):
        current_transform = (
            current_transform
            @ fixed_origins[joint_index]
            @ joint_rotations[:, joint_index]
        )
        link_transforms.append(current_transform)

    return torch.stack(link_transforms, dim=1)


def panda_link_transforms(joint_angles: Tensor) -> Tensor:
    """관절각에서 `panda_link1 ... panda_link7`의 월드 자세를 계산한다.

    단일 configuration ``(7,)``은 ``(7, 4, 4)``를 반환하고, batch
    ``(B, 7)``은 ``(B, 7, 4, 4)``를 반환한다. 베이스 ``panda_link0``의
    월드 자세는 항등행렬로 고정한다. 모든 연산은 PyTorch 안에서 수행되어
    입력 관절각에 대한 gradient를 보존한다.
    """
    batched_angles, is_single_configuration = _validated_joint_angles(
        joint_angles
    )
    transforms = _panda_link_transforms_from_trusted_batch(batched_angles)
    if is_single_configuration:
        return transforms[0]

    return transforms
