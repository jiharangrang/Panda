"""저장된 Stage 7 단일-seed ablation 결과를 세 그림으로 시각화한다."""

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.axes import Axes
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from numpy.typing import ArrayLike, NDArray
from torch import nn

from snu_alcd.collision.planar_circle import CircleObstacle
from snu_alcd.configuration_space.planar_2r import (
    compute_obstacle_collision_masks,
)
from snu_alcd.models.joint_nn import JointNN
from snu_alcd.models.se2_nn import SE2NN


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIRECTORY = PROJECT_ROOT / "outputs" / "stage7_ablation"
METRICS_FIGURE_NAME = "ablation_metrics.png"
DATA_FIGURE_NAME = "training_data_distribution.png"
BOUNDARY_FIGURE_NAME = "collision_boundary_ablation.png"
CONDITION_NAMES = (
    "joint_none",
    "joint_active",
    "link_pose_none",
    "link_pose_active",
)
GROUND_TRUTH_COLORS = ("white", "#d0d0d0")
NONE_COLOR = "#9ecae1"
ACTIVE_COLOR = "#2171b5"
JOINT_COLOR = "#1f77b4"
LINK_POSE_COLOR = "#ff7f0e"
NON_NEAR_COLOR = "#4c78a8"
NEAR_COLOR = "#e45756"


def _validated_metrics_payload(
    metrics_payload: Mapping[str, Any],
) -> Mapping[str, Any]:
    """필요한 네 조건과 수치 지표가 저장된 payload인지 검사한다."""
    conditions = metrics_payload.get("conditions")
    if not isinstance(conditions, Mapping):
        raise ValueError("metrics payload must contain a conditions mapping")
    if tuple(conditions) != CONDITION_NAMES:
        raise ValueError("metrics payload must contain the four ablation conditions")

    required_metric_names = (
        "test_mse",
        "test_collision_accuracy",
        "test_collision_auroc",
        "near_boundary_test_accuracy",
        "near_boundary_test_auroc",
        "final_training_near_boundary_ratio",
    )
    for condition_name in CONDITION_NAMES:
        condition_payload = conditions[condition_name]
        if not isinstance(condition_payload, Mapping):
            raise ValueError("each condition payload must be a mapping")
        condition_metrics = condition_payload.get("metrics")
        if not isinstance(condition_metrics, Mapping):
            raise ValueError("each condition must contain a metrics mapping")
        for metric_name in required_metric_names:
            metric_value = float(condition_metrics.get(metric_name, np.nan))
            if not np.isfinite(metric_value):
                raise ValueError(f"{metric_name} must be finite")

    return conditions


def _metric_value(
    conditions: Mapping[str, Any],
    condition_name: str,
    metric_name: str,
) -> float:
    """검증된 조건 payload에서 하나의 float 지표를 읽는다."""
    return float(conditions[condition_name]["metrics"][metric_name])


def _annotate_bars(
    axes: Axes,
    bars: Sequence[Any],
    *,
    scientific: bool,
) -> None:
    """막대 위에 단일-seed 실제 수치를 표시한다."""
    for bar in bars:
        value = float(bar.get_height())
        label = f"{value:.2e}" if scientific else f"{value:.4f}"
        axes.annotate(
            label,
            xy=(bar.get_x() + bar.get_width() / 2.0, value),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
            rotation=90 if scientific else 0,
        )


def plot_ablation_metrics(
    metrics_payload: Mapping[str, Any],
) -> tuple[Figure, NDArray[np.object_]]:
    """표현별 none/active의 여섯 핵심 지표를 2x3 막대 그림으로 만든다."""
    conditions = _validated_metrics_payload(metrics_payload)
    panels = (
        ("test_mse", "Test MSE", True),
        ("test_collision_accuracy", "Accuracy", False),
        ("test_collision_auroc", "AUROC", False),
        ("near_boundary_test_accuracy", "near-Accuracy", False),
        ("near_boundary_test_auroc", "near-AUROC", False),
        (
            "final_training_near_boundary_ratio",
            "Near-data ratio",
            False,
        ),
    )
    x_positions = np.arange(2)
    bar_width = 0.34
    figure, axes = plt.subplots(2, 3, figsize=(14, 8.5))

    for axes_item, (metric_name, title, scientific) in zip(
        axes.ravel(),
        panels,
        strict=True,
    ):
        none_values = (
            _metric_value(conditions, "joint_none", metric_name),
            _metric_value(conditions, "link_pose_none", metric_name),
        )
        active_values = (
            _metric_value(conditions, "joint_active", metric_name),
            _metric_value(conditions, "link_pose_active", metric_name),
        )
        none_bars = axes_item.bar(
            x_positions - bar_width / 2.0,
            none_values,
            width=bar_width,
            color=NONE_COLOR,
            label="none",
        )
        active_bars = axes_item.bar(
            x_positions + bar_width / 2.0,
            active_values,
            width=bar_width,
            color=ACTIVE_COLOR,
            label="active",
        )
        axes_item.set_xticks(x_positions, labels=("Joint", "LinkPose"))
        axes_item.set_title(title)
        axes_item.grid(axis="y", alpha=0.25)
        _annotate_bars(axes_item, none_bars, scientific=scientific)
        _annotate_bars(axes_item, active_bars, scientific=scientific)

        if metric_name == "test_mse":
            axes_item.set_yscale("log")
            axes_item.set_ylabel("lower is better")
        elif metric_name == "final_training_near_boundary_ratio":
            axes_item.set_ylim(0.0, 1.08)
        else:
            axes_item.set_ylim(0.85, 1.008)

    figure.legend(
        handles=(
            Patch(facecolor=NONE_COLOR, label="none"),
            Patch(facecolor=ACTIVE_COLOR, label="active"),
        ),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncol=2,
        frameon=False,
    )
    figure.suptitle("Stage 7 planar 2R ablation - single seed", y=0.99)
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.88))

    return figure, axes


def _validated_angle_grid(
    joint_angle_values: ArrayLike,
    ground_truth_collision_map: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """증가하는 관절각 축과 같은 크기의 실제 충돌 지도를 검사한다."""
    angle_values = np.asarray(joint_angle_values, dtype=float)
    collision_map = np.asarray(ground_truth_collision_map, dtype=bool)

    if angle_values.ndim != 1 or angle_values.size < 2:
        raise ValueError("joint_angle_values must contain at least two values")
    if not np.all(np.isfinite(angle_values)):
        raise ValueError("joint_angle_values must contain only finite values")
    if np.any(np.diff(angle_values) <= 0.0):
        raise ValueError("joint_angle_values must be strictly increasing")
    expected_shape = (angle_values.size, angle_values.size)
    if collision_map.shape != expected_shape:
        raise ValueError("ground_truth_collision_map must match the angle grid")

    return angle_values, collision_map


def _configure_joint_axes(axes: Axes, angle_values: NDArray[np.float64]) -> None:
    """평면 2R configuration-space 패널에 같은 pi 눈금을 설정한다."""
    pi_ticks = np.linspace(0.0, 2.0 * np.pi, 5)
    pi_tick_labels = (
        r"$0$",
        r"$\frac{\pi}{2}$",
        r"$\pi$",
        r"$\frac{3\pi}{2}$",
        r"$2\pi$",
    )
    axes.set_xticks(pi_ticks, labels=pi_tick_labels)
    axes.set_yticks(pi_ticks, labels=pi_tick_labels)
    axes.set_xlim(angle_values[0], angle_values[-1])
    axes.set_ylim(angle_values[0], angle_values[-1])
    axes.set_xlabel(r"$q_1$")


def _draw_collision_background(
    axes: Axes,
    angle_values: NDArray[np.float64],
    ground_truth_collision_map: NDArray[np.bool_],
) -> None:
    """실제 비충돌 및 충돌 configuration 영역을 공통 배경으로 그린다."""
    color_map = ListedColormap(GROUND_TRUTH_COLORS)
    color_norm = BoundaryNorm([-0.5, 0.5, 1.5], color_map.N)
    axes.imshow(
        ground_truth_collision_map.astype(np.uint8),
        origin="lower",
        extent=(
            angle_values[0],
            angle_values[-1],
            angle_values[0],
            angle_values[-1],
        ),
        interpolation="nearest",
        cmap=color_map,
        norm=color_norm,
        aspect="equal",
    )
    axes.contour(
        angle_values,
        angle_values,
        ground_truth_collision_map.astype(float),
        levels=[0.5],
        colors="black",
        linewidths=0.8,
    )
    _configure_joint_axes(axes, angle_values)


def _validated_training_data(
    joint_angles: ArrayLike,
    distances: ArrayLike,
    *,
    name: str,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """시각화할 2R 관절각과 signed distance 행렬을 검사한다."""
    angle_array = np.asarray(joint_angles, dtype=float)
    distance_array = np.asarray(distances, dtype=float)
    if angle_array.ndim != 2 or angle_array.shape[1] != 2:
        raise ValueError(f"{name}_joint_angles must have shape (N, 2)")
    if distance_array.shape != (angle_array.shape[0], 1):
        raise ValueError(f"{name}_distances must have shape (N, 1)")
    if not np.all(np.isfinite(angle_array)) or not np.all(
        np.isfinite(distance_array)
    ):
        raise ValueError(f"{name} data must contain only finite values")

    return angle_array, distance_array


def plot_training_data_distribution(
    joint_angle_values: ArrayLike,
    ground_truth_collision_map: ArrayLike,
    *,
    initial_joint_angles: ArrayLike,
    initial_distances: ArrayLike,
    joint_active_joint_angles: ArrayLike,
    joint_active_distances: ArrayLike,
    link_pose_active_joint_angles: ArrayLike,
    link_pose_active_distances: ArrayLike,
    near_boundary_distance: float,
) -> tuple[Figure, NDArray[np.object_]]:
    """공유 초기 데이터와 두 active 최종 데이터 분포를 비교한다."""
    angle_values, collision_map = _validated_angle_grid(
        joint_angle_values,
        ground_truth_collision_map,
    )
    near_distance = float(near_boundary_distance)
    if not np.isfinite(near_distance) or near_distance <= 0.0:
        raise ValueError("near_boundary_distance must be positive and finite")

    data_panels = (
        (
            "Initial $D_0$ (shared none)",
            *_validated_training_data(
                initial_joint_angles,
                initial_distances,
                name="initial",
            ),
        ),
        (
            "Joint-active final",
            *_validated_training_data(
                joint_active_joint_angles,
                joint_active_distances,
                name="joint_active",
            ),
        ),
        (
            "LinkPose-active final",
            *_validated_training_data(
                link_pose_active_joint_angles,
                link_pose_active_distances,
                name="link_pose_active",
            ),
        ),
    )
    figure, axes = plt.subplots(1, 3, figsize=(15, 5.2), sharex=True, sharey=True)

    for axes_item, (title, joint_angles, distances) in zip(
        axes,
        data_panels,
        strict=True,
    ):
        _draw_collision_background(axes_item, angle_values, collision_map)
        near_mask = np.abs(distances[:, 0]) <= near_distance
        axes_item.scatter(
            joint_angles[~near_mask, 0],
            joint_angles[~near_mask, 1],
            s=10,
            color=NON_NEAR_COLOR,
            alpha=0.65,
        )
        axes_item.scatter(
            joint_angles[near_mask, 0],
            joint_angles[near_mask, 1],
            s=12,
            color=NEAR_COLOR,
            alpha=0.8,
        )
        axes_item.set_title(f"{title}\n{np.mean(near_mask):.1%} near")

    axes[0].set_ylabel(r"$q_2$")
    figure.legend(
        handles=(
            Patch(facecolor=GROUND_TRUTH_COLORS[1], label="GT collision region"),
            Line2D([], [], marker="o", linestyle="", color=NON_NEAR_COLOR, label="other data"),
            Line2D([], [], marker="o", linestyle="", color=NEAR_COLOR, label="near-boundary data"),
        ),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.92),
        ncol=3,
        frameon=False,
    )
    figure.suptitle("Stage 7 training-data concentration", y=0.99)
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.82))

    return figure, axes


def plot_collision_boundary_ablation(
    joint_angle_values: ArrayLike,
    ground_truth_collision_map: ArrayLike,
    predicted_distance_maps: Mapping[str, ArrayLike],
) -> tuple[Figure, NDArray[np.object_]]:
    """네 모델의 영수준 예측 충돌 경계를 같은 2x2 축에서 비교한다."""
    angle_values, collision_map = _validated_angle_grid(
        joint_angle_values,
        ground_truth_collision_map,
    )
    if tuple(predicted_distance_maps) != CONDITION_NAMES:
        raise ValueError("predicted_distance_maps must contain four conditions")

    expected_shape = collision_map.shape
    distance_maps: dict[str, NDArray[np.float64]] = {}
    for name in CONDITION_NAMES:
        distance_map = np.asarray(predicted_distance_maps[name], dtype=float)
        if distance_map.shape != expected_shape:
            raise ValueError("each predicted distance map must match the angle grid")
        if not np.all(np.isfinite(distance_map)):
            raise ValueError("predicted distance maps must contain finite values")
        distance_maps[name] = distance_map

    panel_settings = (
        ("joint_none", "JointNN - none", JOINT_COLOR),
        ("joint_active", "JointNN - active", JOINT_COLOR),
        ("link_pose_none", "SE2NN - none", LINK_POSE_COLOR),
        ("link_pose_active", "SE2NN - active", LINK_POSE_COLOR),
    )
    figure, axes = plt.subplots(2, 2, figsize=(10.5, 10.0), sharex=True, sharey=True)

    for axes_item, (condition_name, title, color) in zip(
        axes.ravel(),
        panel_settings,
        strict=True,
    ):
        _draw_collision_background(axes_item, angle_values, collision_map)
        predicted_map = distance_maps[condition_name]
        if np.any(predicted_map < 0.0) and np.any(predicted_map > 0.0):
            axes_item.contour(
                angle_values,
                angle_values,
                predicted_map,
                levels=[0.0],
                colors=color,
                linewidths=1.5,
            )
        axes_item.set_title(title)

    axes[0, 0].set_ylabel(r"$q_2$")
    axes[1, 0].set_ylabel(r"$q_2$")
    figure.legend(
        handles=(
            Patch(facecolor=GROUND_TRUTH_COLORS[1], label="GT collision region"),
            Line2D([], [], color="black", linewidth=0.8, label="GT boundary"),
            Line2D([], [], color=JOINT_COLOR, linewidth=1.5, label=r"JointNN $\hat d=0$"),
            Line2D([], [], color=LINK_POSE_COLOR, linewidth=1.5, label=r"SE2NN $\hat d=0$"),
        ),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        ncol=4,
        frameon=False,
    )
    figure.suptitle("Stage 7 collision-boundary ablation", y=0.995)
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))

    return figure, axes


def _load_environment(
    metrics_payload: Mapping[str, Any],
) -> tuple[NDArray[np.float64], tuple[CircleObstacle, ...]]:
    """저장된 JSON에서 링크 길이와 원 장애물 환경을 복원한다."""
    environment = metrics_payload.get("environment")
    if not isinstance(environment, Mapping):
        raise ValueError("metrics payload must contain an environment mapping")
    link_lengths = np.asarray(environment.get("link_lengths"), dtype=float)
    obstacle_payloads = environment.get("obstacles")
    if link_lengths.shape != (2,):
        raise ValueError("stored link_lengths must have shape (2,)")
    if not isinstance(obstacle_payloads, list) or not obstacle_payloads:
        raise ValueError("stored obstacles must be a non-empty list")
    obstacles = tuple(
        CircleObstacle(center=item["center"], radius=item["radius"])
        for item in obstacle_payloads
    )

    return link_lengths, obstacles


def _build_saved_model(
    condition_name: str,
    *,
    condition_payload: Mapping[str, Any],
    hidden_dimensions: Sequence[int],
    link_lengths: NDArray[np.float64],
    model_path: Path,
) -> nn.Module:
    """저장된 표현 이름과 state dict로 JointNN 또는 SE2NN을 복원한다."""
    representation = condition_payload.get("representation")
    if representation == "joint":
        model: nn.Module = JointNN(
            input_dimension=2,
            hidden_dimensions=hidden_dimensions,
        )
    elif representation == "link_pose":
        model = SE2NN(
            link_lengths=link_lengths,
            hidden_dimensions=hidden_dimensions,
        )
    else:
        raise ValueError(f"unsupported representation for {condition_name}")

    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model


def _predict_distance_map(
    model: nn.Module,
    joint_angle_values: NDArray[np.float64],
    *,
    device: torch.device,
    batch_size: int,
) -> NDArray[np.float32]:
    """저장 모델로 평면 관절공간 격자의 거리 지도를 batch 추론한다."""
    q1_grid, q2_grid = np.meshgrid(joint_angle_values, joint_angle_values)
    joint_angle_grid = np.column_stack((q1_grid.ravel(), q2_grid.ravel()))
    joint_angle_tensor = torch.as_tensor(joint_angle_grid, dtype=torch.float32)
    prediction_batches: list[torch.Tensor] = []
    model.to(device)
    model.eval()

    with torch.no_grad():
        for start_index in range(0, joint_angle_tensor.shape[0], batch_size):
            batch = joint_angle_tensor[start_index : start_index + batch_size]
            prediction_batches.append(model(batch.to(device)).cpu())

    return torch.cat(prediction_batches).numpy().reshape(
        joint_angle_values.size,
        joint_angle_values.size,
    )


def save_stage7_ablation_figures(
    output_directory: str | Path = OUTPUT_DIRECTORY,
    *,
    grid_point_count: int = 361,
    inference_batch_size: int = 8192,
    device: str | torch.device = "cpu",
) -> tuple[Path, Path, Path]:
    """저장된 Stage 7 결과를 읽어 지표, 데이터, 경계 PNG를 만든다."""
    if isinstance(grid_point_count, bool) or not isinstance(grid_point_count, int):
        raise TypeError("grid_point_count must be an integer")
    if grid_point_count < 2:
        raise ValueError("grid_point_count must be at least two")
    if isinstance(inference_batch_size, bool) or not isinstance(
        inference_batch_size,
        int,
    ):
        raise TypeError("inference_batch_size must be an integer")
    if inference_batch_size <= 0:
        raise ValueError("inference_batch_size must be positive")

    output_path = Path(output_directory)
    with (output_path / "ablation_metrics.json").open(encoding="utf-8") as file:
        metrics_payload = json.load(file)
    conditions = _validated_metrics_payload(metrics_payload)
    link_lengths, obstacles = _load_environment(metrics_payload)
    protocol = metrics_payload.get("protocol")
    if not isinstance(protocol, Mapping):
        raise ValueError("metrics payload must contain a protocol mapping")
    hidden_dimensions = tuple(int(value) for value in protocol["hidden_dimensions"])
    near_boundary_distance = float(protocol["near_boundary_distance"])

    angle_values = np.linspace(0.0, 2.0 * np.pi, grid_point_count)
    ground_truth_masks = compute_obstacle_collision_masks(
        q1_values=angle_values,
        q2_values=angle_values,
        link_lengths=link_lengths,
        obstacles=obstacles,
    )
    ground_truth_collision_map = np.any(ground_truth_masks, axis=0)

    metrics_figure, _ = plot_ablation_metrics(metrics_payload)
    with np.load(output_path / "initial_training_dataset.npz") as initial_data:
        initial_joint_angles = initial_data["joint_angles"].copy()
        initial_distances = initial_data["distances"].copy()
    with np.load(output_path / "final_training_datasets.npz") as final_data:
        data_figure, _ = plot_training_data_distribution(
            angle_values,
            ground_truth_collision_map,
            initial_joint_angles=initial_joint_angles,
            initial_distances=initial_distances,
            joint_active_joint_angles=final_data["joint_active_joint_angles"],
            joint_active_distances=final_data["joint_active_distances"],
            link_pose_active_joint_angles=(
                final_data["link_pose_active_joint_angles"]
            ),
            link_pose_active_distances=(
                final_data["link_pose_active_distances"]
            ),
            near_boundary_distance=near_boundary_distance,
        )

    prediction_device = torch.device(device)
    predicted_distance_maps: dict[str, NDArray[np.float32]] = {}
    for condition_name in CONDITION_NAMES:
        condition_payload = conditions[condition_name]
        if not isinstance(condition_payload, Mapping):
            raise ValueError("condition payload must be a mapping")
        model = _build_saved_model(
            condition_name,
            condition_payload=condition_payload,
            hidden_dimensions=hidden_dimensions,
            link_lengths=link_lengths,
            model_path=output_path / f"{condition_name}.pt",
        )
        predicted_distance_maps[condition_name] = _predict_distance_map(
            model,
            angle_values,
            device=prediction_device,
            batch_size=inference_batch_size,
        )
    boundary_figure, _ = plot_collision_boundary_ablation(
        angle_values,
        ground_truth_collision_map,
        predicted_distance_maps,
    )

    metrics_path = output_path / METRICS_FIGURE_NAME
    data_path = output_path / DATA_FIGURE_NAME
    boundary_path = output_path / BOUNDARY_FIGURE_NAME
    metrics_figure.savefig(metrics_path, dpi=180, bbox_inches="tight")
    data_figure.savefig(data_path, dpi=180, bbox_inches="tight")
    boundary_figure.savefig(boundary_path, dpi=180, bbox_inches="tight")
    plt.close(metrics_figure)
    plt.close(data_figure)
    plt.close(boundary_figure)

    return metrics_path, data_path, boundary_path


def main() -> None:
    """기본 Stage 7 결과 폴더에서 세 PNG를 생성한다."""
    for figure_path in save_stage7_ablation_figures():
        print(f"saved: {figure_path}", flush=True)


if __name__ == "__main__":
    main()
