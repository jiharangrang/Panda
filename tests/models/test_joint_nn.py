"""JointNN 구조와 입출력 형태 테스트."""

import pytest
import torch
from torch import nn

from snu_alcd.models.joint_nn import JointNN


def test_planar_2r_batch_produces_one_distance_per_configuration() -> None:
    """2R 관절각 묶음을 넣으면 자세마다 거리 하나가 나온다."""
    model = JointNN(input_dimension=2)
    joint_angles = torch.zeros((8, 2), dtype=torch.float32)

    predicted_distances = model(joint_angles)

    assert predicted_distances.shape == (8, 1)
    assert predicted_distances.dtype == torch.float32


def test_default_model_matches_the_paper_layer_dimensions() -> None:
    """기본 모델은 네 개의 128차원 은닉층과 출력층을 사용한다."""
    model = JointNN(input_dimension=2)
    linear_layers = [
        layer for layer in model.network if isinstance(layer, nn.Linear)
    ]
    relu_layers = [
        layer for layer in model.network if isinstance(layer, nn.ReLU)
    ]

    layer_dimensions = [
        (layer.in_features, layer.out_features) for layer in linear_layers
    ]
    assert layer_dimensions == [
        (2, 128),
        (128, 128),
        (128, 128),
        (128, 128),
        (128, 1),
    ]
    assert len(relu_layers) == 4


def test_same_model_class_accepts_six_dof_inputs() -> None:
    """입력 차원만 바꾸면 6-DoF 관절 configuration도 처리한다."""
    model = JointNN(input_dimension=6)
    joint_angles = torch.zeros((4, 6), dtype=torch.float32)

    predicted_distances = model(joint_angles)

    assert predicted_distances.shape == (4, 1)


def test_wrong_joint_input_dimension_is_rejected() -> None:
    """모델 설정과 다른 관절 수를 입력하면 명확한 오류가 발생한다."""
    model = JointNN(input_dimension=2)
    wrong_joint_angles = torch.zeros((3, 6), dtype=torch.float32)

    with pytest.raises(ValueError, match="must match input_dimension"):
        model(wrong_joint_angles)
