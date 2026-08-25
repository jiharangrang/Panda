"""링크 SE(2) 자세 표현으로 최소 signed distance를 예측하는 모델."""

from collections.abc import Sequence

import torch
from torch import Tensor, nn

from snu_alcd.kinematics.planar_se2 import (
    flatten_link_se2_poses,
    link_se2_poses,
)
from snu_alcd.models.joint_nn import DEFAULT_HIDDEN_DIMENSIONS, JointNN


def _validated_link_lengths(link_lengths: Tensor | Sequence[float]) -> Tensor:
    """고정된 로봇 링크 길이를 float32 벡터로 검증한다."""
    lengths = torch.as_tensor(link_lengths, dtype=torch.float32).detach().clone()

    if lengths.ndim != 1:
        raise ValueError("link_lengths must have shape (number_of_links,)")
    if lengths.shape[0] == 0:
        raise ValueError("link_lengths must contain at least one link length")
    if not torch.isfinite(lengths).all().item():
        raise ValueError("link_lengths must contain only finite values")
    if torch.any(lengths <= 0.0).item():
        raise ValueError("link_lengths must be positive")

    return lengths


class SE2NN(nn.Module):
    """관절각을 링크 SE(2) 표현으로 바꾼 뒤 signed distance를 예측한다."""

    def __init__(
        self,
        link_lengths: Tensor | Sequence[float],
        hidden_dimensions: Sequence[int] = DEFAULT_HIDDEN_DIMENSIONS,
    ) -> None:
        """고정 링크 길이와 JointNN과 같은 fully connected 모델을 저장한다."""
        super().__init__()

        validated_link_lengths = _validated_link_lengths(link_lengths)
        self.number_of_links = validated_link_lengths.shape[0]
        self.feature_dimension = 6 * self.number_of_links
        self.register_buffer("link_lengths", validated_link_lengths)
        self.predictor = JointNN(
            input_dimension=self.feature_dimension,
            hidden_dimensions=hidden_dimensions,
        )

    def forward(self, joint_angles: Tensor) -> Tensor:
        """형태가 ``(batch_size, number_of_links)``인 관절각을 예측한다."""
        if not isinstance(joint_angles, Tensor):
            raise TypeError("joint_angles must be a torch.Tensor")
        if joint_angles.ndim != 2:
            raise ValueError(
                "joint_angles must have shape (batch_size, number_of_links)"
            )
        if joint_angles.shape[1] != self.number_of_links:
            raise ValueError(
                "joint_angles second dimension must match number_of_links"
            )

        link_poses = link_se2_poses(joint_angles, self.link_lengths)
        se2_features = flatten_link_se2_poses(link_poses)

        return self.predictor(se2_features)
