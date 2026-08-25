"""관절각을 입력받아 최소 signed distance를 예측하는 JointNN."""

from collections.abc import Sequence

import torch
from torch import Tensor, nn


DEFAULT_HIDDEN_DIMENSIONS = (128, 128, 128, 128)


def _validated_positive_integer(value: int, name: str) -> int:
    """신경망 차원 값이 양의 정수인지 검사한다."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value <= 0:
        raise ValueError(f"{name} must be positive")

    return value


class JointNN(nn.Module):
    """관절 configuration에서 하나의 최소 signed distance를 예측한다."""

    def __init__(
        self,
        input_dimension: int,
        hidden_dimensions: Sequence[int] = DEFAULT_HIDDEN_DIMENSIONS,
    ) -> None:
        """입력층, ReLU 은닉층들, 거리 출력층을 순서대로 만든다."""
        super().__init__()

        self.input_dimension = _validated_positive_integer(
            input_dimension,
            "input_dimension",
        )
        validated_hidden_dimensions = tuple(
            _validated_positive_integer(dimension, "hidden_dimension")
            for dimension in hidden_dimensions
        )
        if not validated_hidden_dimensions:
            raise ValueError("hidden_dimensions must contain at least one value")

        layers: list[nn.Module] = []
        previous_dimension = self.input_dimension

        for hidden_dimension in validated_hidden_dimensions:
            layers.append(nn.Linear(previous_dimension, hidden_dimension))
            layers.append(nn.ReLU())
            previous_dimension = hidden_dimension

        layers.append(nn.Linear(previous_dimension, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, joint_angles: Tensor) -> Tensor:
        """형태가 ``(batch_size, input_dimension)``인 관절각을 예측한다."""
        if joint_angles.ndim != 2:
            raise ValueError("joint_angles must have shape (batch_size, input_dimension)")
        if joint_angles.shape[1] != self.input_dimension:
            raise ValueError(
                "joint_angles second dimension must match input_dimension"
            )

        return self.network(joint_angles)
