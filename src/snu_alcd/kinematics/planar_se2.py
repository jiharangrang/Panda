"""평면 직렬 로봇의 링크별 SE(2) 자세와 신경망 입력 표현."""

from collections.abc import Sequence

import torch
from torch import Tensor


def _validated_joint_angles(joint_angles: Tensor) -> tuple[Tensor, bool]:
    """관절각을 검증하고 batch 형태로 통일한다."""
    if not isinstance(joint_angles, Tensor):
        raise TypeError("joint_angles must be a torch.Tensor")
    if joint_angles.ndim not in (1, 2):
        raise ValueError(
            "joint_angles must have shape (number_of_links,) or "
            "(batch_size, number_of_links)"
        )
    if joint_angles.shape[-1] == 0:
        raise ValueError("joint_angles must contain at least one link angle")
    if not joint_angles.is_floating_point():
        raise TypeError("joint_angles must have a floating-point dtype")
    if not torch.isfinite(joint_angles).all().item():
        raise ValueError("joint_angles must contain only finite values")

    is_single_configuration = joint_angles.ndim == 1
    if is_single_configuration:
        return joint_angles.unsqueeze(0), True

    return joint_angles, False


def _validated_link_lengths(
    link_lengths: Tensor | Sequence[float],
    *,
    joint_angles: Tensor,
) -> Tensor:
    """링크 길이를 관절각과 같은 dtype 및 device의 벡터로 만든다."""
    lengths = torch.as_tensor(
        link_lengths,
        dtype=joint_angles.dtype,
        device=joint_angles.device,
    )

    if lengths.ndim != 1:
        raise ValueError("link_lengths must have shape (number_of_links,)")
    if lengths.shape[0] != joint_angles.shape[-1]:
        raise ValueError(
            "link_lengths must contain one length for each joint angle"
        )
    if not torch.isfinite(lengths).all().item():
        raise ValueError("link_lengths must contain only finite values")
    if torch.any(lengths <= 0.0).item():
        raise ValueError("link_lengths must be positive")

    return lengths


def link_se2_poses(
    joint_angles: Tensor,
    link_lengths: Tensor | Sequence[float],
) -> Tensor:
    """관절각에서 링크 중심 프레임의 월드 기준 SE(2) 자세를 계산한다.

    ``joint_angles``가 단일 configuration ``(N,)``이면 ``(N, 3, 3)``을,
    batch ``(B, N)``이면 ``(B, N, 3, 3)``을 반환한다. 각 프레임 원점은
    링크 선분의 중점이고 x축은 링크가 뻗는 방향이다.
    """
    batched_angles, is_single_configuration = _validated_joint_angles(
        joint_angles
    )
    lengths = _validated_link_lengths(
        link_lengths,
        joint_angles=batched_angles,
    )

    cumulative_angles = torch.cumsum(batched_angles, dim=-1)
    cosines = torch.cos(cumulative_angles)
    sines = torch.sin(cumulative_angles)
    directions = torch.stack((cosines, sines), dim=-1)

    link_displacements = directions * lengths.view(1, -1, 1)
    number_of_configurations = batched_angles.shape[0]
    zero_origin = torch.zeros(
        (number_of_configurations, 1, 2),
        dtype=batched_angles.dtype,
        device=batched_angles.device,
    )
    previous_joint_origins = torch.cat(
        (
            zero_origin,
            torch.cumsum(link_displacements, dim=1)[:, :-1],
        ),
        dim=1,
    )
    link_centers = previous_joint_origins + 0.5 * link_displacements

    first_rows = torch.stack(
        (cosines, -sines, link_centers[..., 0]),
        dim=-1,
    )
    second_rows = torch.stack(
        (sines, cosines, link_centers[..., 1]),
        dim=-1,
    )
    last_rows = torch.zeros_like(first_rows)
    last_rows[..., 2] = 1.0
    poses = torch.stack((first_rows, second_rows, last_rows), dim=-2)

    if is_single_configuration:
        return poses[0]

    return poses


def flatten_link_se2_poses(link_poses: Tensor) -> Tensor:
    """링크 자세의 회전행렬과 이동벡터를 링크 순서대로 펼친다.

    동차변환행렬의 고정된 마지막 행은 제외한다. 단일 자세 묶음
    ``(N, 3, 3)``은 ``(6N,)``으로, batch ``(B, N, 3, 3)``은
    ``(B, 6N)``으로 변환한다.
    """
    if not isinstance(link_poses, Tensor):
        raise TypeError("link_poses must be a torch.Tensor")
    if link_poses.ndim not in (3, 4) or link_poses.shape[-2:] != (3, 3):
        raise ValueError(
            "link_poses must have shape (number_of_links, 3, 3) or "
            "(batch_size, number_of_links, 3, 3)"
        )
    if link_poses.shape[-3] == 0:
        raise ValueError("link_poses must contain at least one link pose")
    if not link_poses.is_floating_point():
        raise TypeError("link_poses must have a floating-point dtype")
    if not torch.isfinite(link_poses).all().item():
        raise ValueError("link_poses must contain only finite values")

    rotation_and_translation = link_poses[..., :2, :]

    if link_poses.ndim == 3:
        return rotation_and_translation.reshape(-1)

    return rotation_and_translation.reshape(link_poses.shape[0], -1)
