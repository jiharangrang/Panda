"""SE2NN 구조, 입력 변환, 학습 연결 테스트."""

import math

import pytest
import torch
from torch import nn

from snu_alcd.models.se2_nn import SE2NN
from snu_alcd.training.supervised import train_model


def test_planar_2r_batch_produces_one_distance_per_configuration() -> None:
    """2R 관절각을 넣으면 configuration마다 거리 하나가 나온다."""
    model = SE2NN(link_lengths=[1.0, 0.5])
    joint_angles = torch.zeros((8, 2), dtype=torch.float32)

    predicted_distances = model(joint_angles)

    assert predicted_distances.shape == (8, 1)
    assert predicted_distances.dtype == torch.float32


def test_planar_2r_uses_twelve_input_features_and_joint_nn_hidden_layers() -> None:
    """2R SE(2) 표현은 12차원이고 은닉층은 JointNN과 동일하다."""
    model = SE2NN(link_lengths=[1.0, 0.5])
    linear_layers = [
        layer for layer in model.predictor.network if isinstance(layer, nn.Linear)
    ]
    relu_layers = [
        layer for layer in model.predictor.network if isinstance(layer, nn.ReLU)
    ]

    layer_dimensions = [
        (layer.in_features, layer.out_features) for layer in linear_layers
    ]
    assert model.feature_dimension == 12
    assert layer_dimensions == [
        (12, 128),
        (128, 128),
        (128, 128),
        (128, 128),
        (128, 1),
    ]
    assert len(relu_layers) == 4


def test_link_lengths_are_saved_as_a_non_trainable_buffer() -> None:
    """로봇 기구학 정보는 optimizer가 바꾸지 않는 buffer로 저장된다."""
    model = SE2NN(link_lengths=[1.0, 0.5])
    buffers = dict(model.named_buffers())
    parameters = dict(model.named_parameters())

    assert "link_lengths" in buffers
    assert "link_lengths" not in parameters
    torch.testing.assert_close(
        buffers["link_lengths"],
        torch.tensor([1.0, 0.5]),
    )


def test_three_link_robot_automatically_uses_eighteen_features() -> None:
    """링크 수를 늘리면 링크당 6개씩 입력 차원이 확장된다."""
    model = SE2NN(
        link_lengths=[1.0, 0.7, 0.4],
        hidden_dimensions=(16, 16),
    )
    joint_angles = torch.zeros((5, 3), dtype=torch.float32)

    predicted_distances = model(joint_angles)
    first_linear_layer = next(
        layer for layer in model.predictor.network if isinstance(layer, nn.Linear)
    )

    assert model.number_of_links == 3
    assert model.feature_dimension == 18
    assert first_linear_layer.in_features == 18
    assert predicted_distances.shape == (5, 1)


def test_predicted_distance_remains_differentiable_by_joint_angles() -> None:
    """모델 출력에서 원래 관절각까지 autograd 연결이 유지된다."""
    model = SE2NN(
        link_lengths=[1.0, 0.5],
        hidden_dimensions=(16, 16),
    ).double()
    joint_angles = torch.tensor(
        [[0.2, -0.4], [0.7, 0.3]],
        dtype=torch.float64,
        requires_grad=True,
    )

    predicted_distances = model(joint_angles)
    predicted_distances.sum().backward()

    assert joint_angles.grad is not None
    assert joint_angles.grad.shape == joint_angles.shape
    assert torch.isfinite(joint_angles.grad).all()


def test_existing_supervised_trainer_accepts_se2_nn_without_changes() -> None:
    """기존 train_model에 관절각과 거리를 그대로 전달해 학습할 수 있다."""
    joint_angles = torch.tensor(
        [
            [0.0, 0.0],
            [0.2, -0.1],
            [0.4, 0.3],
            [0.7, -0.2],
        ],
        dtype=torch.float32,
    )
    target_distances = torch.tensor(
        [[0.5], [0.3], [-0.1], [0.2]],
        dtype=torch.float32,
    )
    model = SE2NN(
        link_lengths=[1.0, 0.5],
        hidden_dimensions=(8,),
    )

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


def test_wrong_joint_input_dimension_is_rejected() -> None:
    """모델의 링크 수와 다른 관절 수를 입력하면 명확히 거부한다."""
    model = SE2NN(link_lengths=[1.0, 0.5])
    wrong_joint_angles = torch.zeros((3, 3), dtype=torch.float32)

    with pytest.raises(ValueError, match="must match number_of_links"):
        model(wrong_joint_angles)


@pytest.mark.parametrize(
    ("link_lengths", "error_message"),
    [
        ([], "at least one link length"),
        ([1.0, 0.0], "link_lengths must be positive"),
        ([1.0, float("nan")], "link_lengths must contain only finite values"),
        ([[1.0, 0.5]], "link_lengths must have shape"),
    ],
)
def test_invalid_link_lengths_are_rejected(
    link_lengths: list[float] | list[list[float]],
    error_message: str,
) -> None:
    """유효하지 않은 로봇 링크 길이로 모델을 만들지 않는다."""
    with pytest.raises(ValueError, match=error_message):
        SE2NN(link_lengths=link_lengths)
