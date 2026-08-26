"""미분 가능한 거리 모델을 사용하는 관절 경로 최적화 테스트."""

import math

import pytest
import torch
from torch import Tensor, nn

from snu_alcd.planning.joint_path_optimizer import (
    PathOptimizationSettings,
    optimize_joint_path,
)


class ParabolicClearanceModel(nn.Module):
    """중간이 솟은 포물선 경계 위쪽의 signed distance를 반환한다."""

    def __init__(self) -> None:
        super().__init__()
        self.offset = nn.Parameter(torch.tensor(0.6))

    def forward(self, joint_angles: Tensor) -> Tensor:
        boundary_height = self.offset - 0.3 * torch.square(joint_angles[:, 0:1])
        return joint_angles[:, 1:2] - boundary_height


def _small_settings(**overrides: float | int) -> PathOptimizationSettings:
    """빠른 테스트에 사용할 설정을 일부 값만 바꿔 생성한다."""
    values: dict[str, float | int] = {
        "number_of_waypoints": 31,
        "iterations": 250,
        "learning_rate": 3e-2,
        "safety_margin": 5e-2,
        "collision_weight": 50.0,
        "smoothness_weight": 1.0,
    }
    values.update(overrides)
    return PathOptimizationSettings(**values)  # type: ignore[arg-type]


def test_optimizer_returns_requested_shape_and_fixed_endpoints() -> None:
    """내부 waypoint만 바뀌고 시작점과 목표점은 그대로 유지된다."""
    model = ParabolicClearanceModel()
    start = torch.tensor([-1.0, 0.5])
    goal = torch.tensor([1.0, 0.5])

    result = optimize_joint_path(
        model,
        start,
        goal,
        joint_limits=[[-1.0, 1.0], [-1.0, 1.0]],
        settings=_small_settings(),
    )

    assert result.optimized_path.shape == (31, 2)
    assert result.predicted_distances.shape == (31, 1)
    torch.testing.assert_close(result.optimized_path[0], start)
    torch.testing.assert_close(result.optimized_path[-1], goal)


def test_optimizer_pushes_initially_colliding_waypoints_toward_free_space() -> None:
    """거리 gradient가 직선 경로의 음수 clearance를 증가시킨다."""
    model = ParabolicClearanceModel()
    start = torch.tensor([-1.0, 0.5])
    goal = torch.tensor([1.0, 0.5])
    initial_path = torch.stack(
        [
            (1.0 - fraction) * start + fraction * goal
            for fraction in torch.linspace(0.0, 1.0, 31)
        ]
    )
    with torch.no_grad():
        initial_minimum_distance = float(model(initial_path)[1:-1].min())

    result = optimize_joint_path(
        model,
        start,
        goal,
        joint_limits=[[-1.0, 1.0], [-1.0, 1.0]],
        settings=_small_settings(),
    )

    final_minimum_distance = float(result.predicted_distances[1:-1].min())
    assert initial_minimum_distance < 0.0
    assert final_minimum_distance > 0.0
    assert result.collision_losses[-1] < result.collision_losses[0]


def test_loss_histories_have_one_finite_value_per_iteration() -> None:
    """전체·충돌·smoothness 손실을 모든 반복에서 기록한다."""
    settings = _small_settings(iterations=12)

    result = optimize_joint_path(
        ParabolicClearanceModel(),
        start_configuration=[-1.0, 0.5],
        goal_configuration=[1.0, 0.5],
        joint_limits=[[-1.0, 1.0], [-1.0, 1.0]],
        settings=settings,
    )

    for losses in (
        result.total_losses,
        result.collision_losses,
        result.smoothness_losses,
    ):
        assert len(losses) == settings.iterations
        assert all(math.isfinite(loss) for loss in losses)


def test_optimizer_does_not_change_model_parameters_or_accumulate_gradients() -> None:
    """경로만 최적화하고 거리 모델의 값과 gradient 상태는 유지한다."""
    model = ParabolicClearanceModel()
    model.train()
    parameter_before = model.offset.detach().clone()

    optimize_joint_path(
        model,
        start_configuration=[-1.0, 0.5],
        goal_configuration=[1.0, 0.5],
        joint_limits=[[-1.0, 1.0], [-1.0, 1.0]],
        settings=_small_settings(iterations=5),
    )

    torch.testing.assert_close(model.offset, parameter_before)
    assert model.offset.grad is None
    assert model.training


def test_waypoints_are_projected_into_joint_limits() -> None:
    """큰 최적화 step이 발생해도 내부 waypoint가 관절 범위를 벗어나지 않는다."""
    result = optimize_joint_path(
        ParabolicClearanceModel(),
        start_configuration=[-1.0, 0.5],
        goal_configuration=[1.0, 0.5],
        joint_limits=[[-1.0, 1.0], [0.0, 0.55]],
        settings=_small_settings(
            iterations=20,
            learning_rate=1.0,
            collision_weight=1_000.0,
        ),
    )

    assert torch.all(result.optimized_path[:, 0] >= -1.0)
    assert torch.all(result.optimized_path[:, 0] <= 1.0)
    assert torch.all(result.optimized_path[:, 1] >= 0.0)
    assert torch.all(result.optimized_path[:, 1] <= 0.55)


def test_optimizer_supports_more_than_two_joints() -> None:
    """경로 차원은 2R에 고정되지 않고 모델 입력 관절 수를 따른다."""

    class SevenJointClearanceModel(nn.Module):
        def forward(self, joint_angles: Tensor) -> Tensor:
            return 10.0 + torch.sum(joint_angles, dim=1, keepdim=True)

    result = optimize_joint_path(
        SevenJointClearanceModel(),
        start_configuration=torch.zeros(7),
        goal_configuration=torch.ones(7),
        joint_limits=[[-2.0, 2.0]] * 7,
        settings=_small_settings(number_of_waypoints=9, iterations=2),
    )

    assert result.optimized_path.shape == (9, 7)
    assert result.predicted_distances.shape == (9, 1)


@pytest.mark.parametrize(
    ("settings_kwargs", "error_type", "message"),
    [
        ({"number_of_waypoints": 2}, ValueError, "at least 3"),
        ({"iterations": 0}, ValueError, "at least 1"),
        ({"learning_rate": 0.0}, ValueError, "positive finite"),
        ({"safety_margin": -0.1}, ValueError, "nonnegative finite"),
        ({"collision_weight": float("inf")}, ValueError, "positive finite"),
        ({"smoothness_weight": -1.0}, ValueError, "nonnegative finite"),
        ({"iterations": True}, TypeError, "must be an integer"),
    ],
)
def test_invalid_settings_are_rejected(
    settings_kwargs: dict[str, float | int],
    error_type: type[Exception],
    message: str,
) -> None:
    """유효하지 않은 반복 횟수와 loss 설정을 일찍 거부한다."""
    with pytest.raises(error_type, match=message):
        PathOptimizationSettings(**settings_kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("start", "goal", "limits", "message"),
    [
        ([0.0], [0.0, 1.0], [[-1.0, 1.0]], "same shape"),
        ([0.0, 0.0], [1.0, 1.0], [[-1.0, 1.0]], "joint_limits"),
        (
            [float("nan"), 0.0],
            [1.0, 1.0],
            [[-1.0, 1.0], [-1.0, 1.0]],
            "finite",
        ),
        (
            [0.0, 0.0],
            [2.0, 0.0],
            [[-1.0, 1.0], [-1.0, 1.0]],
            "within joint_limits",
        ),
        (
            [0.0, 0.0],
            [1.0, 1.0],
            [[1.0, -1.0], [-1.0, 1.0]],
            "minimum must be smaller",
        ),
    ],
)
def test_invalid_path_inputs_are_rejected(
    start: list[float],
    goal: list[float],
    limits: list[list[float]],
    message: str,
) -> None:
    """configuration과 관절 범위의 잘못된 크기나 값을 거부한다."""
    with pytest.raises(ValueError, match=message):
        optimize_joint_path(
            ParabolicClearanceModel(),
            start,
            goal,
            limits,
            settings=_small_settings(iterations=1),
        )


def test_wrong_distance_model_output_shape_is_rejected() -> None:
    """Waypoint마다 거리 하나를 반환하지 않는 모델을 거부한다."""

    class WrongOutputModel(nn.Module):
        def forward(self, joint_angles: Tensor) -> Tensor:
            return torch.sum(joint_angles, dim=1)

    with pytest.raises(ValueError, match="output must have shape"):
        optimize_joint_path(
            WrongOutputModel(),
            start_configuration=[0.0, 0.0],
            goal_configuration=[1.0, 1.0],
            joint_limits=[[-1.0, 1.0], [-1.0, 1.0]],
            settings=_small_settings(iterations=1),
        )
