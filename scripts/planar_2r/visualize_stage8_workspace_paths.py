"""Stage 8 관절 경로를 실제 2R workspace의 로봇 자세로 시각화한다."""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch
from numpy.typing import NDArray

from snu_alcd.collision.planar_circle import (
    DEFAULT_LINK_RADIUS,
    CircleObstacle,
)
from snu_alcd.data.planar_2r import calculate_planar_2r_distances
from snu_alcd.kinematics.planar_2r import forward_kinematics


PROJECT_ROOT = Path(__file__).resolve().parents[2]
STAGE8_OUTPUT_DIRECTORY = PROJECT_ROOT / "outputs" / "stage8_path_planning"
OUTPUT_PATH = STAGE8_OUTPUT_DIRECTORY / "workspace_path_comparison.png"
PATH_SPECS = (
    ("initial_path", "Initial straight path", "black", "initial_path"),
    (
        "uniform_optimized_path",
        "SE2NN-uniform",
        "tab:blue",
        "uniform",
    ),
    (
        "active_optimized_path",
        "SE2NN-active",
        "tab:orange",
        "active",
    ),
)


def _load_environment(
    metrics_payload: Mapping[str, Any],
) -> tuple[NDArray[np.float64], tuple[CircleObstacle, ...]]:
    """Stage 8 지표에서 링크 길이와 원 장애물을 복원한다."""
    environment = metrics_payload.get("environment")
    if not isinstance(environment, Mapping):
        raise ValueError("Stage 8 metrics must contain an environment")

    link_lengths = np.asarray(environment.get("link_lengths"), dtype=float)
    if link_lengths.shape != (2,) or not np.all(np.isfinite(link_lengths)):
        raise ValueError("stored link_lengths must contain two finite values")

    obstacle_payloads = environment.get("obstacles")
    if not isinstance(obstacle_payloads, list) or not obstacle_payloads:
        raise ValueError("stored obstacles must be a non-empty list")
    obstacles = tuple(
        CircleObstacle(center=item["center"], radius=item["radius"])
        for item in obstacle_payloads
    )

    return link_lengths, obstacles


def _load_stage8_results(
    output_directory: Path,
) -> tuple[
    Mapping[str, Any],
    NDArray[np.float64],
    tuple[CircleObstacle, ...],
    dict[str, NDArray[np.float64]],
]:
    """Stage 8 JSON과 NPZ에서 환경과 세 waypoint 경로를 읽는다."""
    metrics_path = output_directory / "path_planning_metrics.json"
    paths_path = output_directory / "optimized_paths.npz"
    if not metrics_path.is_file():
        raise FileNotFoundError(f"missing Stage 8 metrics: {metrics_path}")
    if not paths_path.is_file():
        raise FileNotFoundError(f"missing Stage 8 paths: {paths_path}")

    with metrics_path.open(encoding="utf-8") as metrics_file:
        metrics_payload = json.load(metrics_file)
    if not isinstance(metrics_payload, Mapping):
        raise ValueError("Stage 8 metrics must contain a mapping")
    link_lengths, obstacles = _load_environment(metrics_payload)

    stored_arrays = np.load(paths_path)
    paths: dict[str, NDArray[np.float64]] = {}
    for array_name, _, _, _ in PATH_SPECS:
        if array_name not in stored_arrays.files:
            raise ValueError(f"Stage 8 paths must contain {array_name}")
        path = np.asarray(stored_arrays[array_name], dtype=float)
        if path.ndim != 2 or path.shape[1] != 2 or path.shape[0] < 2:
            raise ValueError(f"{array_name} must have shape (waypoints, 2)")
        if not np.all(np.isfinite(path)):
            raise ValueError(f"{array_name} must contain only finite values")
        paths[array_name] = path

    return metrics_payload, link_lengths, obstacles, paths


def _workspace_positions(
    path: NDArray[np.float64],
    link_lengths: NDArray[np.float64],
) -> NDArray[np.float64]:
    """모든 waypoint를 base, elbow, end-effector 좌표로 변환한다."""
    return np.stack(
        [forward_kinematics(configuration, link_lengths) for configuration in path]
    )


def _minimum_distance(
    metrics_payload: Mapping[str, Any],
    metrics_key: str,
) -> float:
    """초기 또는 모델 경로의 저장된 최소 GT 거리를 읽는다."""
    if metrics_key == "initial_path":
        initial_metrics = metrics_payload.get("initial_path")
        if not isinstance(initial_metrics, Mapping):
            raise ValueError("Stage 8 metrics must contain initial_path")
        value = initial_metrics.get("minimum_ground_truth_distance")
    else:
        conditions = metrics_payload.get("conditions")
        if not isinstance(conditions, Mapping):
            raise ValueError("Stage 8 metrics must contain conditions")
        condition = conditions.get(metrics_key)
        if not isinstance(condition, Mapping):
            raise ValueError(f"Stage 8 metrics must contain {metrics_key}")
        condition_metrics = condition.get("metrics")
        if not isinstance(condition_metrics, Mapping):
            raise ValueError(f"{metrics_key} must contain metrics")
        value = condition_metrics.get("minimum_ground_truth_distance")

    minimum_distance = float(value)
    if not np.isfinite(minimum_distance):
        raise ValueError("minimum ground-truth distance must be finite")

    return minimum_distance


def _draw_obstacles(
    axes: plt.Axes,
    obstacles: tuple[CircleObstacle, ...],
) -> None:
    """실제 장애물과 capsule 중심선용 확장 충돌 경계를 그린다."""
    for obstacle in obstacles:
        axes.add_patch(
            Circle(
                obstacle.center,
                obstacle.radius,
                facecolor="lightcoral",
                edgecolor="firebrick",
                linewidth=1.5,
                alpha=0.55,
                zorder=2,
            )
        )
        axes.add_patch(
            Circle(
                obstacle.center,
                obstacle.radius + DEFAULT_LINK_RADIUS,
                facecolor="none",
                edgecolor="firebrick",
                linestyle="--",
                linewidth=1.0,
                alpha=0.9,
                zorder=2,
            )
        )


def _draw_robot_pose(
    axes: plt.Axes,
    joint_positions: NDArray[np.float64],
    *,
    color: str,
    alpha: float,
    linewidth: float,
    zorder: float,
) -> None:
    """한 configuration의 두 링크 중심선과 관절점을 그린다."""
    axes.plot(
        joint_positions[:, 0],
        joint_positions[:, 1],
        color=color,
        alpha=alpha,
        linewidth=linewidth,
        solid_capstyle="round",
        zorder=zorder,
    )
    axes.scatter(
        joint_positions[:, 0],
        joint_positions[:, 1],
        color=color,
        alpha=alpha,
        s=10.0 + 4.0 * linewidth,
        zorder=zorder + 0.1,
    )


def _draw_workspace_path_panel(
    axes: plt.Axes,
    *,
    title: str,
    path_color: str,
    path: NDArray[np.float64],
    link_lengths: NDArray[np.float64],
    obstacles: tuple[CircleObstacle, ...],
    minimum_ground_truth_distance: float,
    number_of_snapshots: int,
) -> None:
    """한 관절 경로를 장애물 위의 robot pose와 workspace trace로 표시한다."""
    positions = _workspace_positions(path, link_lengths)
    waypoint_distances = calculate_planar_2r_distances(
        path,
        link_lengths,
        obstacles,
    )[:, 0]
    snapshot_indices = np.unique(
        np.rint(
            np.linspace(0, path.shape[0] - 1, number_of_snapshots)
        ).astype(int)
    )

    _draw_obstacles(axes, obstacles)
    axes.plot(
        positions[:, 2, 0],
        positions[:, 2, 1],
        color=path_color,
        linewidth=2.2,
        label="End-effector trace",
        zorder=3,
    )
    axes.plot(
        positions[:, 1, 0],
        positions[:, 1, 1],
        color=path_color,
        linestyle=":",
        linewidth=1.2,
        alpha=0.8,
        label="Elbow trace",
        zorder=3,
    )

    for snapshot_index in snapshot_indices[1:-1]:
        is_colliding = waypoint_distances[snapshot_index] <= 0.0
        _draw_robot_pose(
            axes,
            positions[snapshot_index],
            color="magenta" if is_colliding else path_color,
            alpha=0.9 if is_colliding else 0.24,
            linewidth=2.2 if is_colliding else 1.4,
            zorder=4.0 if is_colliding else 2.5,
        )

    _draw_robot_pose(
        axes,
        positions[0],
        color="tab:green",
        alpha=1.0,
        linewidth=3.0,
        zorder=5.0,
    )
    _draw_robot_pose(
        axes,
        positions[-1],
        color="tab:red",
        alpha=1.0,
        linewidth=3.0,
        zorder=5.0,
    )
    axes.scatter(0.0, 0.0, color="black", marker="s", s=32, zorder=6)

    axes.set(
        title=(
            f"{title}\n"
            rf"minimum GT distance $={minimum_ground_truth_distance:.3f}$"
        ),
        xlabel="$x$",
        ylabel="$y$",
        xlim=(-2.0, 2.0),
        ylim=(-2.0, 2.0),
        aspect="equal",
    )
    axes.grid(alpha=0.2)


def save_workspace_path_comparison(
    stage8_output_directory: str | Path = STAGE8_OUTPUT_DIRECTORY,
    *,
    output_path: str | Path = OUTPUT_PATH,
    number_of_snapshots: int = 11,
) -> Path:
    """Stage 8의 세 경로를 실제 workspace의 정적 비교 이미지로 저장한다."""
    if isinstance(number_of_snapshots, bool) or not isinstance(
        number_of_snapshots,
        int,
    ):
        raise TypeError("number_of_snapshots must be an integer")
    if number_of_snapshots < 3:
        raise ValueError("number_of_snapshots must be at least three")

    metrics_payload, link_lengths, obstacles, paths = _load_stage8_results(
        Path(stage8_output_directory)
    )
    figure, axes = plt.subplots(1, 3, figsize=(16.5, 5.8), sharex=True, sharey=True)
    for axes_item, (array_name, title, color, metrics_key) in zip(
        axes,
        PATH_SPECS,
        strict=True,
    ):
        _draw_workspace_path_panel(
            axes_item,
            title=title,
            path_color=color,
            path=paths[array_name],
            link_lengths=link_lengths,
            obstacles=obstacles,
            minimum_ground_truth_distance=_minimum_distance(
                metrics_payload,
                metrics_key,
            ),
            number_of_snapshots=number_of_snapshots,
        )

    legend_handles = (
        Patch(
            facecolor="lightcoral",
            edgecolor="firebrick",
            alpha=0.55,
            label="Circular obstacle",
        ),
        Line2D(
            [],
            [],
            color="firebrick",
            linestyle="--",
            label="Centerline collision boundary",
        ),
        Line2D([], [], color="gray", linewidth=1.5, label="Intermediate poses"),
        Line2D([], [], color="magenta", linewidth=2.2, label="Colliding pose"),
        Line2D([], [], color="tab:green", linewidth=3.0, label="Start pose"),
        Line2D([], [], color="tab:red", linewidth=3.0, label="Goal pose"),
    )
    figure.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.925),
        ncol=6,
        frameon=False,
    )
    figure.suptitle("Stage 8 paths in the planar 2R workspace", y=0.99)
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.86))

    result_path = Path(output_path)
    result_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(result_path, dpi=200, bbox_inches="tight")
    plt.close(figure)

    return result_path


def main() -> None:
    """기본 Stage 8 결과의 workspace 비교 이미지를 만든다."""
    result_path = save_workspace_path_comparison()
    print(f"saved: {result_path}", flush=True)


if __name__ == "__main__":
    main()
