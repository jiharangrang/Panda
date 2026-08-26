"""저장된 uniform/active SE2NN으로 하나의 2R 관절 경로를 최적화한다."""

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.typing import ArrayLike, NDArray

from snu_alcd.collision.planar_circle import CircleObstacle
from snu_alcd.configuration_space.planar_2r import (
    compute_obstacle_collision_masks,
)
from snu_alcd.data.planar_2r import (
    DEFAULT_JOINT_LIMITS,
    calculate_planar_2r_distances,
)
from snu_alcd.models.se2_nn import SE2NN
from snu_alcd.planning import (
    PathOptimizationResult,
    PathOptimizationSettings,
    optimize_joint_path,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
STAGE7_OUTPUT_DIRECTORY = PROJECT_ROOT / "outputs" / "stage7_ablation"
OUTPUT_DIRECTORY = PROJECT_ROOT / "outputs" / "stage8_path_planning"
DEFAULT_START_CONFIGURATION = (
    19.0 / 18.0 * math.pi,
    1.0 / 3.0 * math.pi,
)
DEFAULT_GOAL_CONFIGURATION = (
    43.0 / 36.0 * math.pi,
    59.0 / 36.0 * math.pi,
)
DEFAULT_VALIDATION_SAMPLES_PER_SEGMENT = 20
DEFAULT_GRID_POINT_COUNT = 361
MODEL_CONDITIONS = {
    "uniform": "link_pose_none",
    "active": "link_pose_active",
}
PATH_COLORS = {
    "uniform": "tab:blue",
    "active": "tab:orange",
}


@dataclass(frozen=True)
class PlannedPathMetrics:
    """한 모델이 만든 경로의 모델 예측 및 GT 평가 결과."""

    minimum_predicted_distance: float
    minimum_ground_truth_distance: float
    collision_free: bool
    path_length: float
    path_distance_mae: float
    final_total_loss: float


@dataclass(frozen=True)
class PlannedPathResult:
    """한 저장 모델의 waypoint 경로와 dense 검증 결과."""

    source_condition: str
    optimized_path: NDArray[np.float64]
    dense_path: NDArray[np.float64]
    predicted_distances: NDArray[np.float64]
    ground_truth_distances: NDArray[np.float64]
    optimization: PathOptimizationResult
    metrics: PlannedPathMetrics


@dataclass(frozen=True)
class Stage8PathPlanningResult:
    """두 SE2NN이 공유하는 문제와 조건별 경로 결과."""

    start_configuration: NDArray[np.float64]
    goal_configuration: NDArray[np.float64]
    initial_path: NDArray[np.float64]
    dense_initial_path: NDArray[np.float64]
    initial_ground_truth_distances: NDArray[np.float64]
    condition_results: dict[str, PlannedPathResult]


def _validated_integer_at_least(value: int, name: str, minimum: int) -> int:
    """Boolean이 아닌 정수가 최솟값 이상인지 확인한다."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")

    return value


def _validated_configuration_pair(
    start_configuration: ArrayLike,
    goal_configuration: ArrayLike,
    joint_limits: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """평면 2R 시작점과 목표점이 같은 형태이고 관절 범위 안인지 확인한다."""
    start = np.asarray(start_configuration, dtype=float)
    goal = np.asarray(goal_configuration, dtype=float)
    if start.shape != (2,) or goal.shape != (2,):
        raise ValueError("start and goal configurations must have shape (2,)")
    if not np.all(np.isfinite(start)) or not np.all(np.isfinite(goal)):
        raise ValueError("start and goal configurations must be finite")

    lower_limits = joint_limits[:, 0]
    upper_limits = joint_limits[:, 1]
    if np.any(start < lower_limits) or np.any(start > upper_limits):
        raise ValueError("start_configuration must lie within joint_limits")
    if np.any(goal < lower_limits) or np.any(goal > upper_limits):
        raise ValueError("goal_configuration must lie within joint_limits")

    return start, goal


def _load_stage7_payload(
    stage7_output_directory: Path,
) -> Mapping[str, Any]:
    """Stage 7 지표 JSON을 읽고 필요한 두 조건이 있는지 확인한다."""
    metrics_path = stage7_output_directory / "ablation_metrics.json"
    if not metrics_path.is_file():
        raise FileNotFoundError(f"missing Stage 7 metrics: {metrics_path}")
    with metrics_path.open(encoding="utf-8") as metrics_file:
        payload = json.load(metrics_file)
    if not isinstance(payload, Mapping):
        raise ValueError("Stage 7 metrics must contain a mapping")

    conditions = payload.get("conditions")
    if not isinstance(conditions, Mapping):
        raise ValueError("Stage 7 metrics must contain conditions")
    expected_procedures = {
        "link_pose_none": "none",
        "link_pose_active": "active",
    }
    for condition_name, procedure in expected_procedures.items():
        condition = conditions.get(condition_name)
        if not isinstance(condition, Mapping):
            raise ValueError(f"missing Stage 7 condition: {condition_name}")
        if condition.get("representation") != "link_pose":
            raise ValueError(f"{condition_name} must use link_pose representation")
        if condition.get("training_procedure") != procedure:
            raise ValueError(
                f"{condition_name} must use {procedure} training procedure"
            )

    return payload


def _load_environment(
    metrics_payload: Mapping[str, Any],
) -> tuple[NDArray[np.float64], tuple[CircleObstacle, ...]]:
    """Stage 7 JSON에 저장된 링크 길이와 장애물을 복원한다."""
    environment = metrics_payload.get("environment")
    if not isinstance(environment, Mapping):
        raise ValueError("Stage 7 metrics must contain an environment")

    link_lengths = np.asarray(environment.get("link_lengths"), dtype=float)
    if link_lengths.shape != (2,):
        raise ValueError("stored link_lengths must have shape (2,)")
    if not np.all(np.isfinite(link_lengths)) or np.any(link_lengths <= 0.0):
        raise ValueError("stored link_lengths must be positive and finite")

    obstacle_payloads = environment.get("obstacles")
    if not isinstance(obstacle_payloads, list) or not obstacle_payloads:
        raise ValueError("stored obstacles must be a non-empty list")
    obstacles: list[CircleObstacle] = []
    for obstacle_payload in obstacle_payloads:
        if not isinstance(obstacle_payload, Mapping):
            raise ValueError("stored obstacle must be a mapping")
        obstacles.append(
            CircleObstacle(
                center=obstacle_payload.get("center"),
                radius=obstacle_payload.get("radius"),
            )
        )

    return link_lengths, tuple(obstacles)


def _load_se2_model(
    stage7_output_directory: Path,
    *,
    condition_name: str,
    link_lengths: NDArray[np.float64],
) -> SE2NN:
    """조건 이름과 로봇 길이가 일치하는 Stage 7 SE2NN을 CPU에 복원한다."""
    checkpoint_path = stage7_output_directory / f"{condition_name}.pt"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"missing Stage 7 checkpoint: {checkpoint_path}")
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    if checkpoint.get("condition") != condition_name:
        raise ValueError(f"checkpoint condition must be {condition_name}")

    checkpoint_lengths = np.asarray(checkpoint.get("link_lengths"), dtype=float)
    if checkpoint_lengths.shape != link_lengths.shape or not np.allclose(
        checkpoint_lengths,
        link_lengths,
        rtol=0.0,
        atol=0.0,
    ):
        raise ValueError("checkpoint and Stage 7 environment link lengths differ")
    hidden_dimensions = checkpoint.get("hidden_dimensions")
    if not isinstance(hidden_dimensions, Sequence) or isinstance(
        hidden_dimensions,
        (str, bytes),
    ):
        raise ValueError("checkpoint must contain hidden_dimensions")

    model = SE2NN(
        link_lengths=link_lengths,
        hidden_dimensions=tuple(int(value) for value in hidden_dimensions),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model


def _linear_path(
    start_configuration: NDArray[np.float64],
    goal_configuration: NDArray[np.float64],
    number_of_waypoints: int,
) -> NDArray[np.float64]:
    """Optimizer와 같은 방식으로 시작점과 목표점을 선형 연결한다."""
    fractions = np.linspace(0.0, 1.0, number_of_waypoints)[:, None]
    return (
        (1.0 - fractions) * start_configuration[None, :]
        + fractions * goal_configuration[None, :]
    )


def _densify_path(
    path: ArrayLike,
    *,
    samples_per_segment: int,
) -> NDArray[np.float64]:
    """각 waypoint 구간을 검증용으로 균일하게 나누고 마지막 점을 붙인다."""
    validated_samples = _validated_integer_at_least(
        samples_per_segment,
        "samples_per_segment",
        1,
    )
    path_array = np.asarray(path, dtype=float)
    if path_array.ndim != 2 or path_array.shape[0] < 2:
        raise ValueError("path must have shape (at_least_two_waypoints, dimensions)")
    if not np.all(np.isfinite(path_array)):
        raise ValueError("path must contain only finite values")

    fractions = (
        np.arange(validated_samples, dtype=float) / validated_samples
    )[None, :, None]
    starts = path_array[:-1, None, :]
    differences = (path_array[1:] - path_array[:-1])[:, None, :]
    segment_samples = starts + fractions * differences

    return np.concatenate(
        (segment_samples.reshape(-1, path_array.shape[1]), path_array[-1:]),
        axis=0,
    )


def _predict_distances(
    model: SE2NN,
    path: NDArray[np.float64],
) -> NDArray[np.float64]:
    """경로 전체를 CPU SE2NN에 한 batch로 입력한다."""
    path_tensor = torch.as_tensor(path, dtype=torch.float32)
    with torch.no_grad():
        predictions = model(path_tensor).cpu().numpy().astype(float)
    if predictions.shape != (path.shape[0], 1):
        raise ValueError("SE2NN must return one distance per path configuration")
    if not np.all(np.isfinite(predictions)):
        raise ValueError("SE2NN predictions must remain finite")

    return predictions


def _path_length(path: NDArray[np.float64]) -> float:
    """이웃 waypoint의 관절 공간 Euclidean 거리를 모두 더한다."""
    return float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))


def _optimize_and_evaluate_condition(
    model: SE2NN,
    *,
    source_condition: str,
    start_configuration: NDArray[np.float64],
    goal_configuration: NDArray[np.float64],
    joint_limits: NDArray[np.float64],
    link_lengths: NDArray[np.float64],
    obstacles: tuple[CircleObstacle, ...],
    optimization_settings: PathOptimizationSettings,
    validation_samples_per_segment: int,
) -> PlannedPathResult:
    """한 모델의 waypoint를 최적화하고 dense 경로를 GT로 평가한다."""
    optimization = optimize_joint_path(
        model,
        start_configuration,
        goal_configuration,
        joint_limits,
        settings=optimization_settings,
    )
    optimized_path = optimization.optimized_path.numpy().astype(float)
    dense_path = _densify_path(
        optimized_path,
        samples_per_segment=validation_samples_per_segment,
    )
    predicted_distances = _predict_distances(model, dense_path)
    ground_truth_distances = calculate_planar_2r_distances(
        dense_path,
        link_lengths,
        obstacles,
    )
    minimum_predicted_distance = float(np.min(predicted_distances))
    minimum_ground_truth_distance = float(np.min(ground_truth_distances))
    metrics = PlannedPathMetrics(
        minimum_predicted_distance=minimum_predicted_distance,
        minimum_ground_truth_distance=minimum_ground_truth_distance,
        collision_free=minimum_ground_truth_distance > 0.0,
        path_length=_path_length(optimized_path),
        path_distance_mae=float(
            np.mean(np.abs(predicted_distances - ground_truth_distances))
        ),
        final_total_loss=optimization.total_losses[-1],
    )

    return PlannedPathResult(
        source_condition=source_condition,
        optimized_path=optimized_path,
        dense_path=dense_path,
        predicted_distances=predicted_distances,
        ground_truth_distances=ground_truth_distances,
        optimization=optimization,
        metrics=metrics,
    )


def plot_path_planning_comparison(
    result: Stage8PathPlanningResult,
    *,
    link_lengths: NDArray[np.float64],
    obstacles: tuple[CircleObstacle, ...],
    joint_limits: NDArray[np.float64],
    safety_margin: float,
    grid_point_count: int,
) -> tuple[Figure, NDArray[np.object_]]:
    """GT configuration space 경로와 진행률별 거리를 두 패널에 그린다."""
    validated_grid_count = _validated_integer_at_least(
        grid_point_count,
        "grid_point_count",
        2,
    )
    q1_values = np.linspace(
        joint_limits[0, 0],
        joint_limits[0, 1],
        validated_grid_count,
    )
    q2_values = np.linspace(
        joint_limits[1, 0],
        joint_limits[1, 1],
        validated_grid_count,
    )
    collision_map = np.any(
        compute_obstacle_collision_masks(
            q1_values,
            q2_values,
            link_lengths,
            obstacles,
        ),
        axis=0,
    )
    q1_grid, q2_grid = np.meshgrid(q1_values, q2_values)

    figure, axes = plt.subplots(1, 2, figsize=(14.0, 6.0))
    configuration_axes, distance_axes = axes
    configuration_axes.contourf(
        q1_grid,
        q2_grid,
        collision_map.astype(float),
        levels=(0.5, 1.5),
        colors=("lightgray",),
    )
    configuration_axes.contour(
        q1_grid,
        q2_grid,
        collision_map.astype(float),
        levels=(0.5,),
        colors="black",
        linewidths=1.0,
    )
    configuration_axes.plot(
        result.initial_path[:, 0],
        result.initial_path[:, 1],
        color="black",
        linestyle="--",
        linewidth=1.5,
        label="Initial straight path",
    )
    for display_name, condition_result in result.condition_results.items():
        configuration_axes.plot(
            condition_result.optimized_path[:, 0],
            condition_result.optimized_path[:, 1],
            color=PATH_COLORS[display_name],
            linestyle="-" if display_name == "uniform" else "--",
            linewidth=2.0,
            marker="o" if display_name == "uniform" else "x",
            markersize=3.5,
            markevery=max(1, condition_result.optimized_path.shape[0] // 10),
            label=f"SE2NN-{display_name}",
        )
    configuration_axes.scatter(
        result.start_configuration[0],
        result.start_configuration[1],
        color="tab:green",
        edgecolor="black",
        s=60,
        zorder=5,
        label="Start",
    )
    configuration_axes.scatter(
        result.goal_configuration[0],
        result.goal_configuration[1],
        color="tab:red",
        edgecolor="black",
        s=60,
        zorder=5,
        label="Goal",
    )
    configuration_axes.set(
        xlabel=r"$q_1$",
        ylabel=r"$q_2$",
        title="Configuration-space paths",
        xlim=tuple(joint_limits[0]),
        ylim=tuple(joint_limits[1]),
        aspect="equal",
    )
    configuration_axes.legend(loc="best", frameon=False)

    for display_name, condition_result in result.condition_results.items():
        progress = np.linspace(0.0, 1.0, condition_result.dense_path.shape[0])
        color = PATH_COLORS[display_name]
        distance_axes.plot(
            progress,
            condition_result.ground_truth_distances[:, 0],
            color=color,
            linewidth=2.0,
            label=f"{display_name} GT",
        )
        distance_axes.plot(
            progress,
            condition_result.predicted_distances[:, 0],
            color=color,
            linestyle="--",
            linewidth=1.3,
            alpha=0.8,
            label=f"{display_name} predicted",
        )
    distance_axes.axhline(
        0.0,
        color="black",
        linewidth=1.0,
        label=r"Collision boundary $d=0$",
    )
    distance_axes.axhline(
        safety_margin,
        color="gray",
        linestyle=":",
        linewidth=1.2,
        label=rf"Safety margin $\epsilon={safety_margin:.2f}$",
    )
    distance_axes.set(
        xlabel="Normalized path progress",
        ylabel="Signed distance",
        title="Predicted and ground-truth clearance",
    )
    distance_axes.grid(alpha=0.25)
    distance_axes.legend(loc="best", frameon=False)

    figure.suptitle("Stage 8 SE2NN path-planning comparison")
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))

    return figure, axes


def _save_results(
    output_directory: Path,
    result: Stage8PathPlanningResult,
    *,
    link_lengths: NDArray[np.float64],
    obstacles: tuple[CircleObstacle, ...],
    joint_limits: NDArray[np.float64],
    optimization_settings: PathOptimizationSettings,
    validation_samples_per_segment: int,
    grid_point_count: int,
) -> tuple[Path, Path, Path]:
    """재현용 JSON/NPZ와 두 패널 비교 PNG를 저장한다."""
    output_directory.mkdir(parents=True, exist_ok=True)
    metrics_path = output_directory / "path_planning_metrics.json"
    paths_path = output_directory / "optimized_paths.npz"
    figure_path = output_directory / "path_planning_comparison.png"

    metrics_payload: dict[str, Any] = {
        "optimization_settings": asdict(optimization_settings),
        "validation_samples_per_segment": validation_samples_per_segment,
        "grid_point_count": grid_point_count,
        "start_configuration": result.start_configuration.tolist(),
        "goal_configuration": result.goal_configuration.tolist(),
        "joint_limits": joint_limits.tolist(),
        "environment": {
            "link_lengths": link_lengths.tolist(),
            "obstacles": [
                {"center": list(obstacle.center), "radius": obstacle.radius}
                for obstacle in obstacles
            ],
        },
        "initial_path": {
            "minimum_ground_truth_distance": float(
                np.min(result.initial_ground_truth_distances)
            ),
            "collision_free": bool(
                np.min(result.initial_ground_truth_distances) > 0.0
            ),
            "path_length": _path_length(result.initial_path),
        },
        "conditions": {
            display_name: {
                "source_condition": condition_result.source_condition,
                "metrics": asdict(condition_result.metrics),
            }
            for display_name, condition_result in result.condition_results.items()
        },
    }
    with metrics_path.open("w", encoding="utf-8") as metrics_file:
        json.dump(metrics_payload, metrics_file, indent=2, ensure_ascii=False)
        metrics_file.write("\n")

    array_payload: dict[str, NDArray[np.float64]] = {
        "initial_path": result.initial_path,
        "dense_initial_path": result.dense_initial_path,
        "initial_ground_truth_distances": (
            result.initial_ground_truth_distances
        ),
    }
    for display_name, condition_result in result.condition_results.items():
        array_payload[f"{display_name}_optimized_path"] = (
            condition_result.optimized_path
        )
        array_payload[f"{display_name}_dense_path"] = condition_result.dense_path
        array_payload[f"{display_name}_predicted_distances"] = (
            condition_result.predicted_distances
        )
        array_payload[f"{display_name}_ground_truth_distances"] = (
            condition_result.ground_truth_distances
        )
    np.savez_compressed(paths_path, **array_payload)

    figure, _ = plot_path_planning_comparison(
        result,
        link_lengths=link_lengths,
        obstacles=obstacles,
        joint_limits=joint_limits,
        safety_margin=optimization_settings.safety_margin,
        grid_point_count=grid_point_count,
    )
    figure.savefig(figure_path, dpi=200, bbox_inches="tight")
    plt.close(figure)

    return metrics_path, paths_path, figure_path


def run_stage8_path_planning(
    *,
    stage7_output_directory: str | Path = STAGE7_OUTPUT_DIRECTORY,
    output_directory: str | Path = OUTPUT_DIRECTORY,
    start_configuration: ArrayLike = DEFAULT_START_CONFIGURATION,
    goal_configuration: ArrayLike = DEFAULT_GOAL_CONFIGURATION,
    optimization_settings: PathOptimizationSettings = PathOptimizationSettings(),
    validation_samples_per_segment: int = (
        DEFAULT_VALIDATION_SAMPLES_PER_SEGMENT
    ),
    grid_point_count: int = DEFAULT_GRID_POINT_COUNT,
) -> Stage8PathPlanningResult:
    """두 Stage 7 SE2NN에 같은 경로 문제를 적용하고 GT 결과를 저장한다."""
    validated_samples = _validated_integer_at_least(
        validation_samples_per_segment,
        "validation_samples_per_segment",
        1,
    )
    validated_grid_count = _validated_integer_at_least(
        grid_point_count,
        "grid_point_count",
        2,
    )
    if not isinstance(optimization_settings, PathOptimizationSettings):
        raise TypeError(
            "optimization_settings must be a PathOptimizationSettings"
        )

    stage7_directory = Path(stage7_output_directory)
    result_directory = Path(output_directory)
    metrics_payload = _load_stage7_payload(stage7_directory)
    link_lengths, obstacles = _load_environment(metrics_payload)
    joint_limits = np.asarray(DEFAULT_JOINT_LIMITS, dtype=float)
    start, goal = _validated_configuration_pair(
        start_configuration,
        goal_configuration,
        joint_limits,
    )
    endpoint_distances = calculate_planar_2r_distances(
        np.stack((start, goal)),
        link_lengths,
        obstacles,
    )
    if np.any(endpoint_distances <= 0.0):
        raise ValueError("start and goal configurations must be GT collision-free")

    initial_path = _linear_path(
        start,
        goal,
        optimization_settings.number_of_waypoints,
    )
    dense_initial_path = _densify_path(
        initial_path,
        samples_per_segment=validated_samples,
    )
    initial_ground_truth_distances = calculate_planar_2r_distances(
        dense_initial_path,
        link_lengths,
        obstacles,
    )

    condition_results: dict[str, PlannedPathResult] = {}
    for display_name, source_condition in MODEL_CONDITIONS.items():
        model = _load_se2_model(
            stage7_directory,
            condition_name=source_condition,
            link_lengths=link_lengths,
        )
        condition_results[display_name] = _optimize_and_evaluate_condition(
            model,
            source_condition=source_condition,
            start_configuration=start,
            goal_configuration=goal,
            joint_limits=joint_limits,
            link_lengths=link_lengths,
            obstacles=obstacles,
            optimization_settings=optimization_settings,
            validation_samples_per_segment=validated_samples,
        )

    result = Stage8PathPlanningResult(
        start_configuration=start,
        goal_configuration=goal,
        initial_path=initial_path,
        dense_initial_path=dense_initial_path,
        initial_ground_truth_distances=initial_ground_truth_distances,
        condition_results=condition_results,
    )
    _save_results(
        result_directory,
        result,
        link_lengths=link_lengths,
        obstacles=obstacles,
        joint_limits=joint_limits,
        optimization_settings=optimization_settings,
        validation_samples_per_segment=validated_samples,
        grid_point_count=validated_grid_count,
    )

    return result


def _print_condition_metrics(
    display_name: str,
    metrics: PlannedPathMetrics,
) -> None:
    """경로 하나의 핵심 GT 결과를 한 줄로 출력한다."""
    print(
        f"SE2NN-{display_name}: "
        f"collision_free={metrics.collision_free}, "
        f"minimum GT distance={metrics.minimum_ground_truth_distance:.6f}, "
        f"path length={metrics.path_length:.6f}, "
        f"path distance MAE={metrics.path_distance_mae:.6f}",
        flush=True,
    )


def main() -> None:
    """기본 단일 경로 문제를 두 Stage 7 SE2NN으로 최적화한다."""
    result = run_stage8_path_planning()
    print(
        "initial path minimum GT distance="
        f"{float(np.min(result.initial_ground_truth_distances)):.6f}",
        flush=True,
    )
    for display_name, condition_result in result.condition_results.items():
        _print_condition_metrics(display_name, condition_result.metrics)
    print(f"outputs: {OUTPUT_DIRECTORY}", flush=True)


if __name__ == "__main__":
    main()
