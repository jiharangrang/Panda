"""고정 데이터 평가용 거리 추론과 회귀 지표 테스트."""

import numpy as np
import pytest
import torch
from torch import nn

from snu_alcd.evaluation.fixed_dataset import (
    calculate_distance_regression_metrics,
    predict_fixed_dataset_distances,
)


def _linear_distance_model() -> nn.Linear:
    """두 입력에서 손으로 계산 가능한 거리 예측기를 만든다."""
    model = nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[1.0, 2.0]]))
    return model


def test_fixed_dataset_prediction_preserves_order_and_shape() -> None:
    """여러 batch의 예측을 원래 표본 순서와 (N, 1) 형태로 합친다."""
    joint_angles = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
            [-1.0, 0.5],
            [2.0, -1.0],
        ]
    )

    result = predict_fixed_dataset_distances(
        _linear_distance_model(),
        joint_angles,
        batch_size=2,
        device="cpu",
    )

    assert result.predicted_distances.shape == (5, 1)
    assert result.predicted_distances.dtype == np.float32
    np.testing.assert_allclose(
        result.predicted_distances[:, 0],
        [1.0, 2.0, 3.0, 0.0, 0.0],
    )
    assert result.inference_seconds >= 0.0


def test_regression_metrics_match_hand_calculation() -> None:
    """전체와 |d| <= 0.1 구간 MSE가 손계산 결과와 같다."""
    metrics = calculate_distance_regression_metrics(
        true_distances=[-0.05, 0.05, 0.20],
        predicted_distances=[0.00, 0.10, 0.10],
        near_boundary_distance=0.1,
    )

    assert metrics.mse == pytest.approx(0.005)
    assert metrics.near_mse == pytest.approx(0.0025)
    assert metrics.sample_count == 3
    assert metrics.near_sample_count == 2


@pytest.mark.parametrize(
    ("joint_angles", "message"),
    [
        (np.zeros(2), "joint_angles must have shape"),
        (np.zeros((0, 2)), "at least one sample"),
        (np.full((2, 2), np.nan), "only finite values"),
    ],
)
def test_invalid_joint_angle_matrices_are_rejected(
    joint_angles: np.ndarray,
    message: str,
) -> None:
    """형태가 잘못됐거나 비어 있거나 유한하지 않은 입력을 거부한다."""
    with pytest.raises(ValueError, match=message):
        predict_fixed_dataset_distances(
            _linear_distance_model(),
            joint_angles,
            batch_size=2,
            device="cpu",
        )


@pytest.mark.parametrize("batch_size", [0, -1])
def test_prediction_batch_size_must_be_positive(batch_size: int) -> None:
    """추론 batch size는 양수여야 한다."""
    with pytest.raises(ValueError, match="batch_size must be positive"):
        predict_fixed_dataset_distances(
            _linear_distance_model(),
            np.zeros((2, 2)),
            batch_size=batch_size,
            device="cpu",
        )


def test_regression_metrics_require_matching_lengths() -> None:
    """GT와 예측 거리의 표본 수가 다르면 거부한다."""
    with pytest.raises(ValueError, match="same number of samples"):
        calculate_distance_regression_metrics(
            true_distances=[-0.1, 0.1],
            predicted_distances=[-0.1],
            near_boundary_distance=0.1,
        )


def test_regression_metrics_require_a_near_boundary_sample() -> None:
    """지정한 경계 폭 안에 표본이 하나도 없으면 거부한다."""
    with pytest.raises(ValueError, match="at least one sample"):
        calculate_distance_regression_metrics(
            true_distances=[-0.3, 0.4],
            predicted_distances=[-0.2, 0.3],
            near_boundary_distance=0.1,
        )


@pytest.mark.parametrize("near_distance", [0.0, -0.1, float("inf")])
def test_near_boundary_distance_must_be_positive_and_finite(
    near_distance: float,
) -> None:
    """근접 평가 폭은 양수인 유한한 값이어야 한다."""
    with pytest.raises(ValueError, match="positive finite"):
        calculate_distance_regression_metrics(
            true_distances=[-0.1, 0.1],
            predicted_distances=[-0.1, 0.1],
            near_boundary_distance=near_distance,
        )
