"""Signed distance 예측에서 충돌 분류 지표를 계산한다."""

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


DEFAULT_NEAR_BOUNDARY_DISTANCE = 0.1


@dataclass(frozen=True)
class CollisionClassificationMetrics:
    """전체 및 충돌 경계 근처의 분류 성능과 표본 수."""

    accuracy: float
    auroc: float
    near_accuracy: float
    near_auroc: float
    sample_count: int
    collision_sample_count: int
    near_sample_count: int
    near_collision_sample_count: int


def _as_distance_vector(values: ArrayLike, *, name: str) -> NDArray[np.float64]:
    """거리 입력을 유한한 비어 있지 않은 일차원 배열로 통일한다."""
    array = np.asarray(values, dtype=float)

    if array.ndim == 1:
        vector = array
    elif array.ndim == 2 and array.shape[1] == 1:
        vector = array[:, 0]
    else:
        raise ValueError(f"{name} must have shape (number_of_samples,) or (number_of_samples, 1)")

    if vector.size == 0:
        raise ValueError(f"{name} must contain at least one sample")
    if not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must contain only finite values")

    return vector


def _validated_binary_labels(labels: ArrayLike) -> NDArray[np.bool_]:
    """AUROC용 label이 비어 있지 않은 0 또는 1의 벡터인지 검사한다."""
    label_array = np.asarray(labels)

    if label_array.ndim != 1 or label_array.size == 0:
        raise ValueError("labels must be a non-empty one-dimensional array")
    if not np.all((label_array == 0) | (label_array == 1)):
        raise ValueError("labels must contain only binary values 0 and 1")

    return label_array.astype(bool)


def _validated_scores(
    scores: ArrayLike,
    *,
    expected_shape: tuple[int, ...],
) -> NDArray[np.float64]:
    """AUROC score가 label과 같은 형태의 유한한 벡터인지 검사한다."""
    score_array = np.asarray(scores, dtype=float)

    if score_array.shape != expected_shape:
        raise ValueError("scores must have the same shape as labels")
    if not np.all(np.isfinite(score_array)):
        raise ValueError("scores must contain only finite values")

    return score_array


def _average_ranks(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """작은 값부터 1 기반 순위를 주고 동점에는 평균 순위를 부여한다."""
    sorted_indices = np.argsort(values, kind="mergesort")
    sorted_values = values[sorted_indices]
    ranks = np.empty(values.shape, dtype=float)
    start_index = 0

    while start_index < values.size:
        end_index = start_index + 1
        while (
            end_index < values.size
            and sorted_values[end_index] == sorted_values[start_index]
        ):
            end_index += 1

        average_rank = (start_index + 1 + end_index) / 2.0
        ranks[sorted_indices[start_index:end_index]] = average_rank
        start_index = end_index

    return ranks


def calculate_binary_auroc(labels: ArrayLike, scores: ArrayLike) -> float:
    """양성 표본의 평균 순위를 이용해 이진 AUROC를 계산한다."""
    binary_labels = _validated_binary_labels(labels)
    score_array = _validated_scores(
        scores,
        expected_shape=binary_labels.shape,
    )
    positive_count = int(np.sum(binary_labels))
    negative_count = int(binary_labels.size - positive_count)

    if positive_count == 0 or negative_count == 0:
        raise ValueError("AUROC requires at least one positive and one negative sample")

    ranks = _average_ranks(score_array)
    positive_rank_sum = float(np.sum(ranks[binary_labels]))
    minimum_positive_rank_sum = positive_count * (positive_count + 1) / 2.0
    auroc = (
        positive_rank_sum - minimum_positive_rank_sum
    ) / (positive_count * negative_count)

    return float(auroc)


def calculate_collision_classification_metrics(
    true_distances: ArrayLike,
    predicted_distances: ArrayLike,
    *,
    near_boundary_distance: float = DEFAULT_NEAR_BOUNDARY_DISTANCE,
) -> CollisionClassificationMetrics:
    """전체와 실제 충돌 경계 근처의 Accuracy 및 AUROC를 계산한다."""
    ground_truth = _as_distance_vector(true_distances, name="true_distances")
    predictions = _as_distance_vector(
        predicted_distances,
        name="predicted_distances",
    )
    if predictions.shape != ground_truth.shape:
        raise ValueError(
            "predicted_distances must contain the same number of samples as true_distances"
        )

    near_distance = float(near_boundary_distance)
    if not math.isfinite(near_distance) or near_distance <= 0.0:
        raise ValueError("near_boundary_distance must be a positive finite value")

    collision_labels = ground_truth <= 0.0
    predicted_collision_labels = predictions <= 0.0
    collision_scores = -predictions
    near_mask = np.abs(ground_truth) <= near_distance
    near_sample_count = int(np.sum(near_mask))
    if near_sample_count == 0:
        raise ValueError("near-boundary subset must contain at least one sample")

    accuracy = float(np.mean(predicted_collision_labels == collision_labels))
    auroc = calculate_binary_auroc(collision_labels, collision_scores)
    near_labels = collision_labels[near_mask]
    near_accuracy = float(
        np.mean(predicted_collision_labels[near_mask] == near_labels)
    )
    near_auroc = calculate_binary_auroc(
        near_labels,
        collision_scores[near_mask],
    )

    return CollisionClassificationMetrics(
        accuracy=accuracy,
        auroc=auroc,
        near_accuracy=near_accuracy,
        near_auroc=near_auroc,
        sample_count=int(ground_truth.size),
        collision_sample_count=int(np.sum(collision_labels)),
        near_sample_count=near_sample_count,
        near_collision_sample_count=int(np.sum(near_labels)),
    )
