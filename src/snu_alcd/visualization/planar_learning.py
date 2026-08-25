"""2R JointNN의 학습 loss와 예측 충돌 경계 시각화."""

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from numpy.typing import ArrayLike


GROUND_TRUTH_COLORS = ("white", "#bdbdbd")


def plot_training_loss(
    training_loss_history: Sequence[float],
    validation_loss_history: Sequence[float] | None = None,
) -> tuple[Figure, Axes]:
    """Epoch별 training MSE와 선택적인 validation MSE를 그린다."""
    training_losses = np.asarray(training_loss_history, dtype=float)

    if training_losses.ndim != 1 or training_losses.size == 0:
        raise ValueError(
            "training_loss_history must be a non-empty one-dimensional sequence"
        )
    if not np.all(np.isfinite(training_losses)):
        raise ValueError("training_loss_history must contain only finite values")

    epochs = np.arange(1, training_losses.size + 1)
    figure, axes = plt.subplots(figsize=(7, 4))
    axes.plot(
        epochs,
        training_losses,
        color="tab:blue",
        linewidth=1.8,
        label="training MSE",
    )

    if validation_loss_history is not None:
        validation_losses = np.asarray(validation_loss_history, dtype=float)
        if validation_losses.shape != training_losses.shape:
            raise ValueError(
                "validation_loss_history must match training_loss_history shape"
            )
        if not np.all(np.isfinite(validation_losses)):
            raise ValueError(
                "validation_loss_history must contain only finite values"
            )
        axes.plot(
            epochs,
            validation_losses,
            color="tab:orange",
            linewidth=1.8,
            label="validation MSE",
        )
        axes.legend()
    axes.set_xlabel("epoch")
    axes.set_ylabel("mean squared error")
    axes.set_title("JointNN training loss")
    axes.grid(True, alpha=0.3)
    figure.tight_layout()

    return figure, axes


def _validated_learning_map_inputs(
    q1_values: ArrayLike,
    q2_values: ArrayLike,
    ground_truth_collision_map: ArrayLike,
    predicted_distance_map: ArrayLike,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """충돌 지도와 예측 거리 지도가 같은 관절각 격자를 사용하는지 검사한다."""
    q1_array = np.asarray(q1_values, dtype=float)
    q2_array = np.asarray(q2_values, dtype=float)
    collision_map = np.asarray(ground_truth_collision_map, dtype=bool)
    predicted_distances = np.asarray(predicted_distance_map, dtype=float)

    if q1_array.ndim != 1 or q2_array.ndim != 1:
        raise ValueError("q1_values and q2_values must be one-dimensional arrays")
    if q1_array.size < 2 or q2_array.size < 2:
        raise ValueError("each angle axis must contain at least two values")

    expected_shape = (q2_array.size, q1_array.size)
    if collision_map.shape != expected_shape:
        raise ValueError("ground_truth_collision_map must match the q2 by q1 grid")
    if predicted_distances.shape != expected_shape:
        raise ValueError("predicted_distance_map must match the q2 by q1 grid")
    if not np.all(np.isfinite(predicted_distances)):
        raise ValueError("predicted_distance_map must contain only finite values")

    return q1_array, q2_array, collision_map, predicted_distances


def plot_planar_learning_result(
    q1_values: ArrayLike,
    q2_values: ArrayLike,
    ground_truth_collision_map: ArrayLike,
    predicted_distance_map: ArrayLike,
    training_joint_angles: ArrayLike | None = None,
) -> tuple[Figure, Axes]:
    """실제 충돌 영역 위에 학습 데이터와 JointNN의 0 경계를 그린다."""
    q1_array, q2_array, collision_map, predicted_distances = (
        _validated_learning_map_inputs(
            q1_values,
            q2_values,
            ground_truth_collision_map,
            predicted_distance_map,
        )
    )
    color_map = ListedColormap(GROUND_TRUTH_COLORS)
    color_norm = BoundaryNorm([-0.5, 0.5, 1.5], color_map.N)
    figure, axes = plt.subplots(figsize=(7, 7))

    axes.imshow(
        collision_map.astype(np.uint8),
        origin="lower",
        extent=(q1_array[0], q1_array[-1], q2_array[0], q2_array[-1]),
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
    contains_negative = bool(np.any(predicted_distances < 0.0))
    contains_positive = bool(np.any(predicted_distances > 0.0))
    if contains_negative and contains_positive:
        axes.contour(
            q1_array,
            q2_array,
            predicted_distances,
            levels=[0.0],
            colors="black",
            linewidths=1.5,
        )
        legend_handles.append(
            Line2D(
                [],
                [],
                color="black",
                linewidth=1.5,
                label="JointNN predicted boundary",
            )
        )

    if training_joint_angles is not None:
        training_angles = np.asarray(training_joint_angles, dtype=float)
        if training_angles.ndim != 2 or training_angles.shape[1] != 2:
            raise ValueError("training_joint_angles must have shape (number_of_samples, 2)")
        if not np.all(np.isfinite(training_angles)):
            raise ValueError("training_joint_angles must contain only finite values")

        axes.scatter(
            training_angles[:, 0],
            training_angles[:, 1],
            color="tab:blue",
            s=10,
            alpha=0.65,
            zorder=4,
        )
        legend_handles.append(
            Line2D(
                [],
                [],
                color="tab:blue",
                marker="o",
                linestyle="none",
                markersize=5,
                label="training data",
            )
        )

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
    axes.set_xlim(q1_array[0], q1_array[-1])
    axes.set_ylim(q2_array[0], q2_array[-1])
    axes.set_xlabel(r"$q_1$")
    axes.set_ylabel(r"$q_2$")
    axes.set_title("JointNN collision-boundary learning")
    axes.legend(handles=legend_handles, loc="upper right")
    figure.tight_layout()

    return figure, axes
