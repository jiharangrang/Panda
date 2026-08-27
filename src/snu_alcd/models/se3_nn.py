"""Panda 링크 SE(3) 자세 표현으로 최소 signed distance를 예측한다."""

from collections.abc import Sequence

import torch
from torch import Tensor, nn

from snu_alcd.kinematics.panda_7dof import PANDA_ARM_DOF
from snu_alcd.kinematics.panda_se3 import (
    _panda_link_se3_features_from_trusted_batch,
)
from snu_alcd.models.joint_nn import DEFAULT_HIDDEN_DIMENSIONS, JointNN


SE3_FEATURES_PER_LINK = 12
PANDA_SE3_FEATURE_DIMENSION = PANDA_ARM_DOF * SE3_FEATURES_PER_LINK


class SE3NN(nn.Module):
    """Panda 관절각을 링크 SE(3) 표현으로 바꿔 거리를 예측한다."""

    def __init__(
        self,
        hidden_dimensions: Sequence[int] = DEFAULT_HIDDEN_DIMENSIONS,
    ) -> None:
        """JointNN과 같은 fully connected 예측기를 84차원 입력으로 만든다."""
        super().__init__()

        self.number_of_links = PANDA_ARM_DOF
        self.feature_dimension = PANDA_SE3_FEATURE_DIMENSION
        self.predictor = JointNN(
            input_dimension=self.feature_dimension,
            hidden_dimensions=hidden_dimensions,
        )

    def forward(self, joint_angles: Tensor) -> Tensor:
        """형태가 ``(batch_size, 7)``인 Panda 관절각의 거리를 예측한다."""
        if not isinstance(joint_angles, Tensor):
            raise TypeError("joint_angles must be a torch.Tensor")
        if joint_angles.ndim != 2:
            raise ValueError("joint_angles must have shape (batch_size, 7)")
        if joint_angles.shape[1] != PANDA_ARM_DOF:
            raise ValueError("joint_angles second dimension must be 7")
        if not joint_angles.is_floating_point():
            raise TypeError("joint_angles must have a floating-point dtype")
        if (
            not torch.compiler.is_compiling()
            and not torch.isfinite(joint_angles).all().item()
        ):
            raise ValueError("joint_angles must contain only finite values")

        se3_features = _panda_link_se3_features_from_trusted_batch(joint_angles)
        return self.predictor(se3_features)
