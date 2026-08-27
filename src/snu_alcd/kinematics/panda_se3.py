"""Panda 링크별 SE(3) 자세를 신경망 입력 특징으로 변환한다."""

import torch
from torch import Tensor

from snu_alcd.kinematics.panda_7dof import (
    _panda_link_transforms_from_trusted_batch,
    panda_link_transforms,
)


def flatten_link_se3_poses(link_poses: Tensor) -> Tensor:
    """링크 자세의 회전행렬과 이동벡터를 링크 순서대로 펼친다.

    동차변환행렬의 고정된 마지막 행 ``[0, 0, 0, 1]``은 제외한다.
    단일 자세 묶음 ``(N, 4, 4)``은 ``(12N,)``으로, batch
    ``(B, N, 4, 4)``은 ``(B, 12N)``으로 변환한다.
    """
    if not isinstance(link_poses, Tensor):
        raise TypeError("link_poses must be a torch.Tensor")
    if link_poses.ndim not in (3, 4) or link_poses.shape[-2:] != (4, 4):
        raise ValueError(
            "link_poses must have shape (number_of_links, 4, 4) or "
            "(batch_size, number_of_links, 4, 4)"
        )
    if link_poses.shape[-3] == 0:
        raise ValueError("link_poses must contain at least one link pose")
    if not link_poses.is_floating_point():
        raise TypeError("link_poses must have a floating-point dtype")
    if not torch.isfinite(link_poses).all().item():
        raise ValueError("link_poses must contain only finite values")

    rotation_and_translation = link_poses[..., :3, :]

    if link_poses.ndim == 3:
        return rotation_and_translation.reshape(-1)

    return rotation_and_translation.reshape(link_poses.shape[0], -1)


def panda_link_se3_features(joint_angles: Tensor) -> Tensor:
    """7개 관절각을 7개 링크의 84차원 SE(3) 특징으로 변환한다.

    기존 ``panda_link_transforms`` 순기구학을 그대로 사용하므로 단일
    configuration ``(7,)``은 ``(84,)``를, batch ``(B, 7)``은
    ``(B, 84)``를 반환하며 관절각에 대한 gradient를 보존한다.
    """
    return flatten_link_se3_poses(panda_link_transforms(joint_angles))


def _panda_link_se3_features_from_trusted_batch(joint_angles: Tensor) -> Tensor:
    """검증된 ``(B, 7)`` batch를 컴파일 가능한 SE(3) 특징으로 바꾼다."""
    link_poses = _panda_link_transforms_from_trusted_batch(joint_angles)
    return link_poses[..., :3, :].reshape(joint_angles.shape[0], -1)
