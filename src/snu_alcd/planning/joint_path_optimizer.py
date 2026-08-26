"""미분 가능한 충돌거리 모델로 관절 공간 경로를 최적화한다."""

import math
from dataclasses import dataclass

import torch
from numpy.typing import ArrayLike
from torch import Tensor, nn


@dataclass(frozen=True)
class PathOptimizationSettings:
    """Waypoint 경로 최적화에 공통으로 적용할 설정."""

    number_of_waypoints: int = 64
    iterations: int = 2_000
    learning_rate: float = 3e-2
    safety_margin: float = 8e-2
    collision_weight: float = 100.0
    smoothness_weight: float = 1.0

    def __post_init__(self) -> None:
        """반복 횟수와 loss 계수가 유효한지 확인한다."""
        _validate_integer_at_least(
            self.number_of_waypoints,
            "number_of_waypoints",
            minimum=3,
        )
        _validate_integer_at_least(
            self.iterations,
            "iterations",
            minimum=1,
        )
        _validate_positive_finite(self.learning_rate, "learning_rate")
        _validate_nonnegative_finite(self.safety_margin, "safety_margin")
        _validate_positive_finite(self.collision_weight, "collision_weight")
        _validate_nonnegative_finite(
            self.smoothness_weight,
            "smoothness_weight",
        )


@dataclass(frozen=True)
class PathOptimizationResult:
    """최적화한 경로와 반복별 손실 기록."""

    optimized_path: Tensor
    predicted_distances: Tensor
    total_losses: tuple[float, ...]
    collision_losses: tuple[float, ...]
    smoothness_losses: tuple[float, ...]


def _validate_integer_at_least(
    value: int,
    name: str,
    *,
    minimum: int,
) -> int:
    """Boolean이 아닌 정수가 주어진 최솟값 이상인지 확인한다."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")

    return value


def _validate_positive_finite(value: float, name: str) -> float:
    """실수 설정값이 유한한 양수인지 확인한다."""
    validated_value = float(value)
    if not math.isfinite(validated_value) or validated_value <= 0.0:
        raise ValueError(f"{name} must be a positive finite value")

    return validated_value


def _validate_nonnegative_finite(value: float, name: str) -> float:
    """실수 설정값이 유한한 음이 아닌 수인지 확인한다."""
    validated_value = float(value)
    if not math.isfinite(validated_value) or validated_value < 0.0:
        raise ValueError(f"{name} must be a nonnegative finite value")

    return validated_value


def _model_device_and_dtype(model: nn.Module) -> tuple[torch.device, torch.dtype]:
    """모델의 첫 floating-point parameter 또는 buffer 설정을 사용한다."""
    for value in (*model.parameters(), *model.buffers()):
        if value.is_floating_point():
            return value.device, value.dtype

    return torch.device("cpu"), torch.float32


def _as_configuration_tensor(
    value: ArrayLike | Tensor,
    *,
    name: str,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    """한 configuration을 모델과 같은 장치와 dtype의 벡터로 바꾼다."""
    configuration = torch.as_tensor(value, device=device, dtype=dtype)
    if configuration.ndim != 1 or configuration.shape[0] == 0:
        raise ValueError(f"{name} must have shape (number_of_joints,)")
    if not bool(torch.all(torch.isfinite(configuration))):
        raise ValueError(f"{name} must contain only finite values")

    return configuration.detach().clone()


def _as_joint_limit_tensor(
    joint_limits: ArrayLike | Tensor,
    *,
    number_of_joints: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    """관절별 최솟값과 최댓값을 담은 행렬인지 확인한다."""
    limits = torch.as_tensor(joint_limits, device=device, dtype=dtype)
    if limits.shape != (number_of_joints, 2):
        raise ValueError("joint_limits must have shape (number_of_joints, 2)")
    if not bool(torch.all(torch.isfinite(limits))):
        raise ValueError("joint_limits must contain only finite values")
    if bool(torch.any(limits[:, 0] >= limits[:, 1])):
        raise ValueError(
            "each joint minimum must be smaller than its maximum"
        )

    return limits.detach().clone()


def _validate_configuration_limits(
    configuration: Tensor,
    joint_limits: Tensor,
    *,
    name: str,
) -> None:
    """고정 시작점 또는 목표점이 관절 범위 안에 있는지 확인한다."""
    lower_limits = joint_limits[:, 0]
    upper_limits = joint_limits[:, 1]
    if bool(
        torch.any(configuration < lower_limits)
        or torch.any(configuration > upper_limits)
    ):
        raise ValueError(f"{name} must lie within joint_limits")


def _linear_path(
    start_configuration: Tensor,
    goal_configuration: Tensor,
    number_of_waypoints: int,
) -> Tensor:
    """시작점과 목표점을 관절 공간에서 선형 보간한다."""
    fractions = torch.linspace(
        0.0,
        1.0,
        number_of_waypoints,
        device=start_configuration.device,
        dtype=start_configuration.dtype,
    ).unsqueeze(1)
    return (
        (1.0 - fractions) * start_configuration.unsqueeze(0)
        + fractions * goal_configuration.unsqueeze(0)
    )


def _validated_predictions(
    distance_model: nn.Module,
    path: Tensor,
) -> Tensor:
    """모델이 각 waypoint마다 유한한 거리 하나를 반환하는지 확인한다."""
    predicted_distances = distance_model(path)
    expected_shape = (path.shape[0], 1)
    if predicted_distances.shape != expected_shape:
        raise ValueError(
            "distance_model output must have shape (number_of_waypoints, 1)"
        )
    if not bool(torch.all(torch.isfinite(predicted_distances))):
        raise ValueError("distance_model output must contain only finite values")

    return predicted_distances


def _path_losses(
    path: Tensor,
    predicted_distances: Tensor,
    settings: PathOptimizationSettings,
) -> tuple[Tensor, Tensor, Tensor]:
    """내부 waypoint 충돌 손실과 이웃 waypoint smoothness를 계산한다."""
    internal_distances = predicted_distances[1:-1, 0]
    collision_violations = torch.relu(
        settings.safety_margin - internal_distances
    )
    collision_loss = torch.mean(torch.square(collision_violations))

    waypoint_differences = path[1:] - path[:-1]
    smoothness_loss = torch.mean(
        torch.sum(torch.square(waypoint_differences), dim=1)
    )
    total_loss = (
        settings.collision_weight * collision_loss
        + settings.smoothness_weight * smoothness_loss
    )

    return total_loss, collision_loss, smoothness_loss


def optimize_joint_path(
    distance_model: nn.Module,
    start_configuration: ArrayLike | Tensor,
    goal_configuration: ArrayLike | Tensor,
    joint_limits: ArrayLike | Tensor,
    *,
    settings: PathOptimizationSettings = PathOptimizationSettings(),
) -> PathOptimizationResult:
    """시작과 목표를 고정하고 내부 waypoint만 거리 gradient로 최적화한다.

    반환 tensor는 다른 장치의 모델에도 동일하게 저장하고 시각화할 수 있도록
    gradient가 분리된 CPU tensor이다. 거리 모델의 parameter는 optimizer에 넣지
    않으며, 호출 전의 train/eval 상태도 복원한다.
    """
    if not isinstance(distance_model, nn.Module):
        raise TypeError("distance_model must be a torch.nn.Module")
    if not isinstance(settings, PathOptimizationSettings):
        raise TypeError("settings must be a PathOptimizationSettings")

    device, dtype = _model_device_and_dtype(distance_model)
    start_tensor = _as_configuration_tensor(
        start_configuration,
        name="start_configuration",
        device=device,
        dtype=dtype,
    )
    goal_tensor = _as_configuration_tensor(
        goal_configuration,
        name="goal_configuration",
        device=device,
        dtype=dtype,
    )
    if start_tensor.shape != goal_tensor.shape:
        raise ValueError(
            "start_configuration and goal_configuration must have the same shape"
        )

    validated_joint_limits = _as_joint_limit_tensor(
        joint_limits,
        number_of_joints=start_tensor.shape[0],
        device=device,
        dtype=dtype,
    )
    _validate_configuration_limits(
        start_tensor,
        validated_joint_limits,
        name="start_configuration",
    )
    _validate_configuration_limits(
        goal_tensor,
        validated_joint_limits,
        name="goal_configuration",
    )

    initial_path = _linear_path(
        start_tensor,
        goal_tensor,
        settings.number_of_waypoints,
    )
    internal_waypoints = nn.Parameter(initial_path[1:-1].clone())
    optimizer = torch.optim.Adam(
        [internal_waypoints],
        lr=settings.learning_rate,
    )
    lower_limits = validated_joint_limits[:, 0]
    upper_limits = validated_joint_limits[:, 1]
    total_losses: list[float] = []
    collision_losses: list[float] = []
    smoothness_losses: list[float] = []

    was_training = distance_model.training
    distance_model.eval()
    try:
        for _ in range(settings.iterations):
            path = torch.cat(
                (
                    start_tensor.unsqueeze(0),
                    internal_waypoints,
                    goal_tensor.unsqueeze(0),
                ),
                dim=0,
            )
            predicted_distances = _validated_predictions(distance_model, path)
            total_loss, collision_loss, smoothness_loss = _path_losses(
                path,
                predicted_distances,
                settings,
            )

            if not bool(torch.isfinite(total_loss)):
                raise ValueError("path optimization loss must remain finite")

            optimizer.zero_grad(set_to_none=True)
            (path_gradient,) = torch.autograd.grad(
                total_loss,
                internal_waypoints,
            )
            if not bool(torch.all(torch.isfinite(path_gradient))):
                raise ValueError("path optimization gradient must remain finite")
            internal_waypoints.grad = path_gradient
            optimizer.step()

            with torch.no_grad():
                internal_waypoints.copy_(
                    torch.minimum(
                        torch.maximum(internal_waypoints, lower_limits),
                        upper_limits,
                    )
                )

            total_losses.append(float(total_loss.detach().cpu()))
            collision_losses.append(float(collision_loss.detach().cpu()))
            smoothness_losses.append(float(smoothness_loss.detach().cpu()))

        optimized_path = torch.cat(
            (
                start_tensor.unsqueeze(0),
                internal_waypoints,
                goal_tensor.unsqueeze(0),
            ),
            dim=0,
        )
        with torch.no_grad():
            final_predictions = _validated_predictions(
                distance_model,
                optimized_path,
            )

        result = PathOptimizationResult(
            optimized_path=optimized_path.detach().cpu().clone(),
            predicted_distances=final_predictions.detach().cpu().clone(),
            total_losses=tuple(total_losses),
            collision_losses=tuple(collision_losses),
            smoothness_losses=tuple(smoothness_losses),
        )
    finally:
        distance_model.train(was_training)

    return result
