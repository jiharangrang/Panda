"""충돌 분류 Accuracy, AUROC와 경계 근처 지표 테스트."""

import numpy as np
import pytest

from snu_alcd.evaluation.collision_metrics import (
    calculate_binary_auroc,
    calculate_collision_classification_metrics,
)


def test_perfect_distance_predictions_produce_perfect_metrics() -> None:
    """전체와 경계 근처에서 순서와 0 임계값이 맞으면 모든 지표가 1이다."""
    metrics = calculate_collision_classification_metrics(
        true_distances=[-0.3, -0.05, 0.03, 0.5],
        predicted_distances=[-0.25, -0.02, 0.04, 0.4],
    )

    assert metrics.accuracy == pytest.approx(1.0)
    assert metrics.auroc == pytest.approx(1.0)
    assert metrics.near_accuracy == pytest.approx(1.0)
    assert metrics.near_auroc == pytest.approx(1.0)
    assert metrics.sample_count == 4
    assert metrics.collision_sample_count == 2
    assert metrics.near_sample_count == 2
    assert metrics.near_collision_sample_count == 1


def test_auroc_can_be_perfect_when_zero_threshold_accuracy_is_not() -> None:
    """Score 순서가 맞아도 예측거리가 이동하면 Accuracy만 낮아질 수 있다."""
    metrics = calculate_collision_classification_metrics(
        true_distances=[-0.2, -0.05, 0.03, 0.4],
        predicted_distances=[-0.1, 0.01, 0.02, 0.3],
    )

    assert metrics.accuracy == pytest.approx(0.75)
    assert metrics.auroc == pytest.approx(1.0)
    assert metrics.near_accuracy == pytest.approx(0.5)
    assert metrics.near_auroc == pytest.approx(1.0)


def test_reversed_collision_scores_produce_zero_auroc() -> None:
    """모든 충돌 score가 비충돌 score보다 작으면 AUROC는 0이다."""
    auroc = calculate_binary_auroc(
        labels=[1, 1, 0, 0],
        scores=[-2.0, -1.0, 1.0, 2.0],
    )

    assert auroc == pytest.approx(0.0)


def test_tied_positive_and_negative_scores_receive_half_credit() -> None:
    """양성과 음성 score가 같으면 해당 순서 비교는 절반으로 계산한다."""
    auroc = calculate_binary_auroc(
        labels=[1, 0],
        scores=[0.0, 0.0],
    )

    assert auroc == pytest.approx(0.5)


def test_column_vectors_and_flat_vectors_produce_the_same_metrics() -> None:
    """프로젝트의 (M, 1) 거리 배열과 일반 (M,) 배열을 모두 지원한다."""
    true_distances = np.array([-0.2, -0.05, 0.03, 0.4])
    predicted_distances = np.array([-0.1, 0.01, 0.02, 0.3])

    flat_metrics = calculate_collision_classification_metrics(
        true_distances,
        predicted_distances,
    )
    column_metrics = calculate_collision_classification_metrics(
        true_distances[:, None],
        predicted_distances[:, None],
    )

    assert flat_metrics == column_metrics


def test_near_subset_is_selected_from_ground_truth_distance() -> None:
    """예측이 경계에서 멀어도 실제거리가 near이면 평가 표본에 포함한다."""
    metrics = calculate_collision_classification_metrics(
        true_distances=[-0.3, -0.05, 0.04, 0.5],
        predicted_distances=[-0.2, 1.0, 2.0, 0.4],
        near_boundary_distance=0.1,
    )

    assert metrics.near_sample_count == 2
    assert metrics.near_collision_sample_count == 1


@pytest.mark.parametrize(
    ("true_distances", "predicted_distances", "error_message"),
    [
        ([], [], "at least one sample"),
        ([[-0.1, 0.1]], [[-0.1], [0.1]], "must have shape"),
        ([-0.1, 0.1], [-0.1], "same number of samples"),
        ([-0.1, float("nan")], [-0.1, 0.1], "only finite values"),
    ],
)
def test_invalid_distance_inputs_are_rejected(
    true_distances: list[float] | list[list[float]],
    predicted_distances: list[float] | list[list[float]],
    error_message: str,
) -> None:
    """형태, 길이 또는 유한성에 문제가 있는 거리 배열을 거부한다."""
    with pytest.raises(ValueError, match=error_message):
        calculate_collision_classification_metrics(
            true_distances,
            predicted_distances,
        )


@pytest.mark.parametrize("near_distance", [0.0, -0.1, float("inf")])
def test_near_boundary_distance_must_be_positive_and_finite(
    near_distance: float,
) -> None:
    """Near 평가 폭은 양수인 유한한 거리여야 한다."""
    with pytest.raises(ValueError, match="positive finite"):
        calculate_collision_classification_metrics(
            true_distances=[-0.1, 0.1],
            predicted_distances=[-0.1, 0.1],
            near_boundary_distance=near_distance,
        )


def test_full_auroc_requires_both_collision_classes() -> None:
    """전체 데이터가 한 클래스뿐이면 AUROC가 정의되지 않는다."""
    with pytest.raises(ValueError, match="one positive and one negative"):
        calculate_collision_classification_metrics(
            true_distances=[-0.3, -0.2, -0.1],
            predicted_distances=[-0.2, -0.1, -0.05],
        )


def test_near_auroc_requires_both_collision_classes() -> None:
    """Near subset이 한 클래스뿐이면 near-AUROC가 정의되지 않는다."""
    with pytest.raises(ValueError, match="one positive and one negative"):
        calculate_collision_classification_metrics(
            true_distances=[-0.2, 0.03, 0.08, 0.4],
            predicted_distances=[-0.1, 0.02, 0.06, 0.3],
        )
