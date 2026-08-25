"""2R active learning의 경계 표본 분포와 진행 과정 시각화."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from numpy.typing import ArrayLike, NDArray

from snu_alcd.active_learning.boundary_sampling import DEFAULT_BOUNDARY_SCALE
from snu_alcd.visualization.planar_learning import GROUND_TRUTH_COLORS


COLLISION_POINT_COLOR = "tab:red"
FREE_POINT_COLOR = "tab:blue"


@dataclass(frozen=True)
class PlanarActiveLearningSnapshot:
    """한 active iteration의 학습 데이터와 JointNN 예측 지도를 저장한다."""

    iteration: int
    training_joint_angles: ArrayLike
    training_distances: ArrayLike
    predicted_distance_map: ArrayLike


def _validated_angle_grid(
    q1_values: ArrayLike,
    q2_values: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """두 관절각 축이 유한한 1차원 격자인지 검사한다."""
    q1_array = np.asarray(q1_values, dtype=float)
    q2_array = np.asarray(q2_values, dtype=float)

    if q1_array.ndim != 1 or q2_array.ndim != 1:
        raise ValueError("q1_values and q2_values must be one-dimensional arrays")
    if q1_array.size < 2 or q2_array.size < 2:
        raise ValueError("each angle axis must contain at least two values")
    if not np.all(np.isfinite(q1_array)) or not np.all(np.isfinite(q2_array)):
        raise ValueError("angle axes must contain only finite values")

    return q1_array, q2_array


def _validated_map(
    values: ArrayLike,
    expected_shape: tuple[int, int],
    name: str,
    *,
    dtype: type[bool] | type[float] = float,
) -> np.ndarray:
    """관절각 격자와 같은 크기의 지도인지 검사한다."""
    value_map = np.asarray(values, dtype=dtype)
    if value_map.shape != expected_shape:
        raise ValueError(f"{name} must match the q2 by q1 grid")
    if dtype is float and not np.all(np.isfinite(value_map)):
        raise ValueError(f"{name} must contain only finite values")

    return value_map


def _validated_snapshot(
    snapshot: PlanarActiveLearningSnapshot,
    expected_map_shape: tuple[int, int],
) -> tuple[int, NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Snapshot의 iteration, 데이터 행과 예측 지도 형태를 검사한다."""
    if not isinstance(snapshot, PlanarActiveLearningSnapshot):
        raise TypeError("snapshots must contain PlanarActiveLearningSnapshot values")
    if (
        isinstance(snapshot.iteration, bool)
        or not isinstance(snapshot.iteration, (int, np.integer))
        or snapshot.iteration < 0
    ):
        raise ValueError("snapshot iteration must be a non-negative integer")

    joint_angles = np.asarray(snapshot.training_joint_angles, dtype=float)
    distances = np.asarray(snapshot.training_distances, dtype=float)
    if joint_angles.ndim != 2 or joint_angles.shape[1] != 2:
        raise ValueError(
            "snapshot training_joint_angles must have shape "
            "(number_of_samples, 2)"
        )
    if distances.ndim != 2 or distances.shape[1] != 1:
        raise ValueError(
            "snapshot training_distances must have shape (number_of_samples, 1)"
        )
    if joint_angles.shape[0] == 0 or joint_angles.shape[0] != distances.shape[0]:
        raise ValueError("snapshot joint angles and distances must have the same rows")
    if not np.all(np.isfinite(joint_angles)):
        raise ValueError("snapshot joint angles must contain only finite values")
    if not np.all(np.isfinite(distances)):
        raise ValueError("snapshot distances must contain only finite values")

    predicted_distance_map = _validated_map(
        snapshot.predicted_distance_map,
        expected_map_shape,
        "snapshot predicted_distance_map",
    )
    return (
        int(snapshot.iteration),
        joint_angles,
        distances,
        predicted_distance_map,
    )


def _set_planar_angle_axes(axes: Axes) -> None:
    """2R configuration-space 축을 pi 단위 눈금으로 표시한다."""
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
    axes.set_xlabel(r"$q_1$")
    axes.set_ylabel(r"$q_2$")


def plot_boundary_sampling_density(
    q1_values: ArrayLike,
    q2_values: ArrayLike,
    predicted_distance_map: ArrayLike,
    *,
    sigma_e: float = DEFAULT_BOUNDARY_SCALE,
) -> tuple[Figure, Axes]:
    """JointNN의 예측 거리 지도를 논문 식 (9)의 target density로 그린다."""
    q1_array, q2_array = _validated_angle_grid(q1_values, q2_values)
    expected_shape = (q2_array.size, q1_array.size)
    predicted_distances = _validated_map(
        predicted_distance_map,
        expected_shape,
        "predicted_distance_map",
    )
    boundary_scale = float(sigma_e)
    if not math.isfinite(boundary_scale) or boundary_scale <= 0.0:
        raise ValueError("sigma_e must be a positive finite value")

    target_density = np.exp(
        -(np.square(predicted_distances) / boundary_scale**2)
    )
    figure, axes = plt.subplots(figsize=(7, 7))
    density_image = axes.imshow(
        target_density,
        origin="lower",
        extent=(q1_array[0], q1_array[-1], q2_array[0], q2_array[-1]),
        interpolation="nearest",
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
        aspect="equal",
    )
    figure.colorbar(
        density_image,
        ax=axes,
        label=r"$h_\theta(q)$",
    )
    _set_planar_angle_axes(axes)
    axes.set_xlim(q1_array[0], q1_array[-1])
    axes.set_ylim(q2_array[0], q2_array[-1])
    axes.set_title("Boundary-sampling target density")
    figure.tight_layout()

    return figure, axes


def _plot_snapshot_on_axes(
    axes: Axes,
    q1_values: NDArray[np.float64],
    q2_values: NDArray[np.float64],
    collision_map: NDArray[np.bool_],
    snapshot: PlanarActiveLearningSnapshot,
    *,
    show_legend: bool,
) -> None:
    """한 snapshot의 실제 충돌 영역, 예측 경계와 학습 점을 그린다."""
    iteration, joint_angles, distances, predicted_distance_map = (
        _validated_snapshot(
            snapshot,
            (q2_values.size, q1_values.size),
        )
    )
    color_map = ListedColormap(GROUND_TRUTH_COLORS)
    color_norm = BoundaryNorm([-0.5, 0.5, 1.5], color_map.N)
    axes.imshow(
        collision_map.astype(np.uint8),
        origin="lower",
        extent=(q1_values[0], q1_values[-1], q2_values[0], q2_values[-1]),
        interpolation="nearest",
        cmap=color_map,
        norm=color_norm,
        aspect="equal",
    )

    legend_handles: list[Patch | Line2D] = [
        Patch(
            facecolor=GROUND_TRUTH_COLORS[1],
            label="ground-truth collision",
        )
    ]
    if np.any(predicted_distance_map < 0.0) and np.any(
        predicted_distance_map > 0.0
    ):
        axes.contour(
            q1_values,
            q2_values,
            predicted_distance_map,
            levels=[0.0],
            colors="black",
            linewidths=1.3,
        )
        legend_handles.append(
            Line2D(
                [],
                [],
                color="black",
                linewidth=1.3,
                label="JointNN boundary",
            )
        )

    collision_points = distances[:, 0] <= 0.0
    free_points = ~collision_points
    if np.any(collision_points):
        axes.scatter(
            joint_angles[collision_points, 0],
            joint_angles[collision_points, 1],
            color=COLLISION_POINT_COLOR,
            s=9,
            alpha=0.7,
            zorder=4,
        )
        legend_handles.append(
            Line2D(
                [],
                [],
                color=COLLISION_POINT_COLOR,
                marker="o",
                linestyle="none",
                markersize=4,
                label="collision data",
            )
        )
    if np.any(free_points):
        axes.scatter(
            joint_angles[free_points, 0],
            joint_angles[free_points, 1],
            color=FREE_POINT_COLOR,
            s=9,
            alpha=0.7,
            zorder=4,
        )
        legend_handles.append(
            Line2D(
                [],
                [],
                color=FREE_POINT_COLOR,
                marker="o",
                linestyle="none",
                markersize=4,
                label="free data",
            )
        )

    _set_planar_angle_axes(axes)
    axes.set_xlim(q1_values[0], q1_values[-1])
    axes.set_ylim(q2_values[0], q2_values[-1])
    axes.set_title(f"active iteration {iteration}")
    if show_legend:
        axes.legend(handles=legend_handles, loc="upper right", fontsize=8)


def _validated_metric_series(
    iterations: ArrayLike,
    values: ArrayLike,
    name: str,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Iteration과 0부터 1 사이 metric이 같은 길이인지 검사한다."""
    iteration_array = np.asarray(iterations, dtype=float)
    value_array = np.asarray(values, dtype=float)

    if iteration_array.ndim != 1 or iteration_array.size == 0:
        raise ValueError("iterations must be a non-empty one-dimensional array")
    if value_array.shape != iteration_array.shape:
        raise ValueError(f"{name} must have the same shape as iterations")
    if not np.all(np.isfinite(iteration_array)) or np.any(iteration_array < 0.0):
        raise ValueError("iterations must contain only non-negative finite values")
    if not np.all(np.isfinite(value_array)) or np.any(
        (value_array < 0.0) | (value_array > 1.0)
    ):
        raise ValueError(f"{name} must contain values in the range [0, 1]")

    return iteration_array, value_array


def plot_active_learning_progress(
    q1_values: ArrayLike,
    q2_values: ArrayLike,
    ground_truth_collision_map: ArrayLike,
    snapshots: Sequence[PlanarActiveLearningSnapshot],
    near_boundary_iterations: ArrayLike,
    near_boundary_ratios: ArrayLike,
) -> tuple[Figure, NDArray[np.object_]]:
    """세 snapshot과 학습 데이터의 경계 근처 비율을 2x2로 그린다."""
    q1_array, q2_array = _validated_angle_grid(q1_values, q2_values)
    expected_shape = (q2_array.size, q1_array.size)
    collision_map = _validated_map(
        ground_truth_collision_map,
        expected_shape,
        "ground_truth_collision_map",
        dtype=bool,
    )
    snapshot_list = list(snapshots)
    if len(snapshot_list) != 3:
        raise ValueError("snapshots must contain exactly three values")
    for snapshot in snapshot_list:
        _validated_snapshot(snapshot, expected_shape)
    snapshot_list.sort(key=lambda snapshot: snapshot.iteration)

    ratio_iterations, ratios = _validated_metric_series(
        near_boundary_iterations,
        near_boundary_ratios,
        "near_boundary_ratios",
    )
    figure, axes = plt.subplots(2, 2, figsize=(12, 10))
    flat_axes = axes.ravel()
    for snapshot_index, snapshot in enumerate(snapshot_list):
        _plot_snapshot_on_axes(
            flat_axes[snapshot_index],
            q1_array,
            q2_array,
            collision_map,
            snapshot,
            show_legend=snapshot_index == 0,
        )

    ratio_axes = flat_axes[3]
    ratio_axes.plot(
        ratio_iterations,
        ratios,
        color="black",
        linewidth=1.8,
    )
    ratio_axes.set_xlabel("active iteration")
    ratio_axes.set_ylabel("near-boundary data ratio")
    ratio_axes.set_ylim(0.0, 1.0)
    ratio_axes.set_title(r"training data with $|d| \leq 0.05$")
    ratio_axes.grid(True, alpha=0.3)
    figure.suptitle("Planar 2R active-learning progress", fontsize=15)
    figure.tight_layout()

    return figure, axes


def plot_active_learning_accuracy(
    iterations: ArrayLike,
    collision_accuracies: ArrayLike,
    near_boundary_accuracies: ArrayLike,
) -> tuple[Figure, Axes]:
    """전체와 경계 근처 validation 충돌 정확도를 함께 그린다."""
    iteration_array, accuracy_array = _validated_metric_series(
        iterations,
        collision_accuracies,
        "collision_accuracies",
    )
    _, near_accuracy_array = _validated_metric_series(
        iterations,
        near_boundary_accuracies,
        "near_boundary_accuracies",
    )

    figure, axes = plt.subplots(figsize=(7, 4))
    axes.plot(
        iteration_array,
        accuracy_array,
        color="tab:blue",
        linewidth=1.8,
        label="validation collision accuracy",
    )
    axes.plot(
        iteration_array,
        near_accuracy_array,
        color="tab:orange",
        linewidth=1.8,
        label="near-boundary validation accuracy",
    )
    axes.set_xlabel("active iteration")
    axes.set_ylabel("collision accuracy")
    axes.set_ylim(0.0, 1.0)
    axes.set_title("Active-learning validation accuracy")
    axes.grid(True, alpha=0.3)
    axes.legend()
    figure.tight_layout()

    return figure, axes
