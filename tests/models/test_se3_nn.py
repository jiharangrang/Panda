"""Panda SE3NN 구조, 입력 변환, 학습 연결 테스트."""

import math

import pytest
import torch
from torch import nn

from snu_alcd.models.se3_nn import (
    PANDA_SE3_FEATURE_DIMENSION,
    SE3NN,
)
from snu_alcd.training.supervised import train_model


def test_panda_batch_produces_one_distance_per_configuration() -> None:
    """7자유도 configuration마다 signed distance 하나를 출력한다."""
    model = SE3NN()
    joint_angles = torch.zeros((8, 7), dtype=torch.float32)

    predicted_distances = model(joint_angles)

    assert predicted_distances.shape == (8, 1)
    assert predicted_distances.dtype == torch.float32


def test_model_uses_eighty_four_features_and_joint_nn_hidden_layers() -> None:
    """7개 SE(3) 자세는 84차원이고 은닉층은 JointNN과 동일하다."""
    model = SE3NN()
    linear_layers = [
        layer for layer in model.predictor.network if isinstance(layer, nn.Linear)
    ]
    relu_layers = [
        layer for layer in model.predictor.network if isinstance(layer, nn.ReLU)
    ]

    layer_dimensions = [
        (layer.in_features, layer.out_features) for layer in linear_layers
    ]
    assert model.number_of_links == 7
    assert model.feature_dimension == PANDA_SE3_FEATURE_DIMENSION == 84
    assert layer_dimensions == [
        (84, 128),
        (128, 128),
        (128, 128),
        (128, 128),
        (128, 1),
    ]
    assert len(relu_layers) == 4


def test_default_model_has_expected_parameter_count() -> None:
    """기본 SE3NN은 기구학 파라미터 없이 학습 파라미터 60,545개를 갖는다."""
    model = SE3NN()

    parameter_count = sum(parameter.numel() for parameter in model.parameters())

    assert parameter_count == 60_545


def test_predicted_distance_remains_differentiable_by_joint_angles() -> None:
    """예측거리에서 원래 7개 관절각까지 autograd 연결이 유지된다."""
    model = SE3NN(hidden_dimensions=(16, 16)).double()
    joint_angles = torch.tensor(
        [
            [0.0, -0.4, 0.0, -1.8, 0.0, 1.4, 0.7],
            [0.2, -0.2, 0.1, -1.5, -0.1, 1.7, 0.4],
        ],
        dtype=torch.float64,
        requires_grad=True,
    )

    predicted_distances = model(joint_angles)
    predicted_distances.sum().backward()

    assert joint_angles.grad is not None
    assert joint_angles.grad.shape == joint_angles.shape
    assert torch.isfinite(joint_angles.grad).all()


def test_model_compiles_as_one_full_graph_without_validation_breaks() -> None:
    """학습 forward는 Tensor.item graph break 없이 하나의 graph가 된다."""
    model = SE3NN(hidden_dimensions=(16, 16))
    compiled_model = torch.compile(model, backend="eager", fullgraph=True)
    joint_angles = torch.tensor(
        [[0.0, -0.4, 0.0, -1.8, 0.0, 1.4, 0.7]],
        dtype=torch.float32,
    )

    expected = model(joint_angles)
    actual = compiled_model(joint_angles)

    torch.testing.assert_close(actual, expected)


def test_existing_supervised_trainer_accepts_se3_nn_without_changes() -> None:
    """기존 train_model이 관절각과 거리로 SE3NN도 그대로 학습한다."""
    joint_angles = torch.tensor(
        [
            [0.0, -0.4, 0.0, -1.8, 0.0, 1.4, 0.7],
            [0.2, -0.2, 0.1, -1.5, -0.1, 1.7, 0.4],
            [-0.3, 0.1, -0.2, -2.0, 0.2, 1.2, -0.5],
            [0.4, -0.6, 0.3, -1.2, -0.3, 2.0, 0.2],
        ],
        dtype=torch.float32,
    )
    target_distances = torch.tensor(
        [[0.5], [0.3], [-0.1], [0.2]],
        dtype=torch.float32,
    )
    model = SE3NN(hidden_dimensions=(8,))

    history = train_model(
        model,
        joint_angles,
        target_distances,
        epochs=2,
        batch_size=2,
        learning_rate=1e-3,
        shuffle=False,
    )

    assert len(history.training_losses) == 2
    assert all(math.isfinite(loss) for loss in history.training_losses)


@pytest.mark.parametrize(
    ("invalid_angles", "expected_exception", "error_message"),
    [
        ([[0.0] * 7], TypeError, "must be a torch.Tensor"),
        (torch.zeros(7), ValueError, "must have shape"),
        (torch.zeros((2, 6)), ValueError, "second dimension must be 7"),
        (
            torch.zeros((2, 7), dtype=torch.int64),
            TypeError,
            "floating-point dtype",
        ),
        (
            torch.full((2, 7), float("nan")),
            ValueError,
            "only finite values",
        ),
    ],
)
def test_invalid_joint_inputs_are_rejected(
    invalid_angles: object,
    expected_exception: type[Exception],
    error_message: str,
) -> None:
    """SE3NN의 batch 입력 계약을 벗어난 관절각을 명확히 거부한다."""
    model = SE3NN(hidden_dimensions=(8,))

    with pytest.raises(expected_exception, match=error_message):
        model(invalid_angles)  # type: ignore[arg-type]
