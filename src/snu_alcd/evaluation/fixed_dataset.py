"""고정 관절각 데이터셋의 거리 예측과 회귀 지표를 계산한다."""

import math
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch
from numpy.typing import ArrayLike, NDArray
from torch import Tensor, nn


@dataclass(frozen=True)
class FixedDatasetPrediction:
    """고정 데이터 전체의 거리 예측과 순수 추론 시간."""

    predicted_distances: NDArray[np.float32]
    inference_seconds: float


@dataclass(frozen=True)
class DistanceRegressionMetrics:
    """전체 및 실제 충돌 경계 근처의 거리 MSE와 표본 수."""

    mse: float
    near_mse: float
    sample_count: int
    near_sample_count: int


def _validated_positive_integer(value: int, name: str) -> int:
    """설정값이 bool이 아닌 양의 정수인지 검사한다."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def _as_joint_angle_matrix(joint_angles: ArrayLike | Tensor) -> Tensor:
    """관절각을 유한한 비어 있지 않은 CPU float32 행렬로 통일한다."""
    joint_tensor = torch.as_tensor(joint_angles, dtype=torch.float32)
    if joint_tensor.ndim != 2:
        raise ValueError(
            "joint_angles must have shape "
            "(number_of_samples, input_dimension)"
        )
    if joint_tensor.shape[0] == 0:
        raise ValueError("joint_angles must contain at least one sample")
    if not bool(torch.all(torch.isfinite(joint_tensor))):
        raise ValueError("joint_angles must contain only finite values")
    return joint_tensor.cpu()


def _as_distance_vector(values: ArrayLike, *, name: str) -> NDArray[np.float64]:
    """거리 배열을 유한한 비어 있지 않은 float64 벡터로 통일한다."""
    array = np.asarray(values, dtype=float)
    if array.ndim == 1:
        vector = array
    elif array.ndim == 2 and array.shape[1] == 1:
        vector = array[:, 0]
    else:
        raise ValueError(
            f"{name} must have shape (number_of_samples,) or "
            "(number_of_samples, 1)"
        )
    if vector.size == 0:
        raise ValueError(f"{name} must contain at least one sample")
    if not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must contain only finite values")
    return vector


def predict_fixed_dataset_distances(
    model: nn.Module,
    joint_angles: ArrayLike | Tensor,
    *,
    batch_size: int,
    device: str | torch.device = "cpu",
) -> FixedDatasetPrediction:
    """관절각 전체를 장치에 한 번 올리고 batch별 거리 예측을 반환한다."""
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module")
    validated_batch_size = _validated_positive_integer(
        batch_size,
        "batch_size",
    )
    prediction_device = torch.device(device)
    if prediction_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA prediction requires available CUDA")

    joint_tensor = _as_joint_angle_matrix(joint_angles).to(prediction_device)
    model.to(prediction_device)
    model.eval()
    predicted_distances = torch.empty(
        (joint_tensor.shape[0], 1),
        dtype=torch.float32,
        device=prediction_device,
    )

    if prediction_device.type == "cuda":
        torch.cuda.synchronize(prediction_device)
    start_time = perf_counter()
    with torch.inference_mode():
        for start_index in range(0, joint_tensor.shape[0], validated_batch_size):
            end_index = start_index + validated_batch_size
            batch_predictions = model(joint_tensor[start_index:end_index])
            expected_shape = (
                min(end_index, joint_tensor.shape[0]) - start_index,
                1,
            )
            if batch_predictions.shape != expected_shape:
                raise ValueError(
                    "model output must have shape (batch_size, 1)"
                )
            if not bool(torch.all(torch.isfinite(batch_predictions))):
                raise RuntimeError("model predictions became non-finite")
            predicted_distances[start_index:end_index] = batch_predictions

    if prediction_device.type == "cuda":
        torch.cuda.synchronize(prediction_device)
    inference_seconds = perf_counter() - start_time
    prediction_array = (
        predicted_distances.cpu().numpy().astype(np.float32, copy=False)
    )
    return FixedDatasetPrediction(
        predicted_distances=prediction_array,
        inference_seconds=inference_seconds,
    )


def calculate_distance_regression_metrics(
    true_distances: ArrayLike,
    predicted_distances: ArrayLike,
    *,
    near_boundary_distance: float,
) -> DistanceRegressionMetrics:
    """전체와 실제 충돌 경계 근처의 거리 MSE를 계산한다."""
    ground_truth = _as_distance_vector(true_distances, name="true_distances")
    predictions = _as_distance_vector(
        predicted_distances,
        name="predicted_distances",
    )
    if predictions.shape != ground_truth.shape:
        raise ValueError(
            "predicted_distances must contain the same number of samples "
            "as true_distances"
        )

    near_distance = float(near_boundary_distance)
    if not math.isfinite(near_distance) or near_distance <= 0.0:
        raise ValueError("near_boundary_distance must be a positive finite value")
    near_mask = np.abs(ground_truth) <= near_distance
    near_sample_count = int(np.sum(near_mask))
    if near_sample_count == 0:
        raise ValueError("near-boundary subset must contain at least one sample")

    squared_errors = np.square(predictions - ground_truth)
    return DistanceRegressionMetrics(
        mse=float(np.mean(squared_errors)),
        near_mse=float(np.mean(squared_errors[near_mask])),
        sample_count=int(ground_truth.size),
        near_sample_count=near_sample_count,
    )
