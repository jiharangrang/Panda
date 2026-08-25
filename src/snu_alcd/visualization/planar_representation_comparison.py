"""2R JointNN과 SE2NN의 loss 및 충돌 경계를 비교해 시각화한다."""

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from numpy.typing import ArrayLike


JOINT_NN_COLOR = "tab:blue"
SE2_NN_COLOR = "tab:orange"
GROUND_TRUTH_COLORS = ("white", "#bdbdbd")

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT_DIRECTORY = (
    PROJECT_ROOT / "outputs" / "stage6_representation_comparison"
)
LOSS_FIGURE_NAME = "loss_comparison.png"
BOUNDARY_FIGURE_NAME = "collision_boundary_comparison.png"


def _validated_loss_histories(
    joint_nn_training_losses: Sequence[float],
    joint_nn_validation_losses: Sequence[float],
    se2_nn_training_losses: Sequence[float],
    se2_nn_validation_losses: Sequence[float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """네 loss 기록을 같은 길이의 양수 일차원 배열로 검증한다."""
    named_histories = {
        "joint_nn_training_losses": joint_nn_training_losses,
        "joint_nn_validation_losses": joint_nn_validation_losses,
        "se2_nn_training_losses": se2_nn_training_losses,
        "se2_nn_validation_losses": se2_nn_validation_losses,
    }
    validated_histories: list[np.ndarray] = []
    expected_shape: tuple[int, ...] | None = None

    for name, history in named_histories.items():
        losses = np.asarray(history, dtype=float)
        if losses.ndim != 1 or losses.size == 0:
            raise ValueError(f"{name} must be a non-empty one-dimensional sequence")
        if not np.all(np.isfinite(losses)):
            raise ValueError(f"{name} must contain only finite values")
        if np.any(losses <= 0.0):
            raise ValueError(f"{name} must contain only positive values")
        if expected_shape is None:
            expected_shape = losses.shape
        elif losses.shape != expected_shape:
            raise ValueError("all loss histories must have the same shape")
        validated_histories.append(losses)

    return tuple(validated_histories)  # type: ignore[return-value]


def plot_loss_comparison(
    joint_nn_training_losses: Sequence[float],
    joint_nn_validation_losses: Sequence[float],
    se2_nn_training_losses: Sequence[float],
    se2_nn_validation_losses: Sequence[float],
) -> tuple[Figure, np.ndarray]:
    """두 모델의 training 및 validation MSE를 같은 로그 축에서 비교한다."""
    (
        joint_training,
        joint_validation,
        se2_training,
        se2_validation,
    ) = _validated_loss_histories(
        joint_nn_training_losses,
        joint_nn_validation_losses,
        se2_nn_training_losses,
        se2_nn_validation_losses,
    )
    epochs = np.arange(1, joint_training.size + 1)
    figure, axes = plt.subplots(
        1,
        2,
        figsize=(12, 4.5),
        sharex=True,
        sharey=True,
    )

    for axes_item, joint_losses, se2_losses, title in (
        (axes[0], joint_training, se2_training, "Training MSE"),
        (axes[1], joint_validation, se2_validation, "Validation MSE"),
    ):
        axes_item.plot(
            epochs,
            joint_losses,
            color=JOINT_NN_COLOR,
            linewidth=1.8,
            label="JointNN",
        )
        axes_item.plot(
            epochs,
            se2_losses,
            color=SE2_NN_COLOR,
            linewidth=1.8,
            label="SE2NN",
        )
        axes_item.set_yscale("log")
        axes_item.set_xlabel("epoch")
        axes_item.set_title(title)
        axes_item.grid(True, which="both", alpha=0.3)

    axes[0].set_ylabel("mean squared error")
    figure.legend(
        handles=axes[0].lines,
        labels=("JointNN", "SE2NN"),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.91),
        ncol=2,
        frameon=False,
    )
    figure.suptitle("Planar 2R representation learning comparison", y=0.98)
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.82))

    return figure, axes


def _validated_boundary_inputs(
    joint_angle_values: ArrayLike,
    ground_truth_collision_map: ArrayLike,
    joint_nn_distance_map: ArrayLike,
    se2_nn_distance_map: ArrayLike,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """세 충돌 지도가 동일한 정사각 관절각 격자를 사용하는지 검사한다."""
    angle_values = np.asarray(joint_angle_values, dtype=float)
    ground_truth = np.asarray(ground_truth_collision_map, dtype=bool)
    joint_distances = np.asarray(joint_nn_distance_map, dtype=float)
    se2_distances = np.asarray(se2_nn_distance_map, dtype=float)

    if angle_values.ndim != 1 or angle_values.size < 2:
        raise ValueError(
            "joint_angle_values must be a one-dimensional array with at least two values"
        )
    if not np.all(np.isfinite(angle_values)):
        raise ValueError("joint_angle_values must contain only finite values")
    if np.any(np.diff(angle_values) <= 0.0):
        raise ValueError("joint_angle_values must be strictly increasing")

    expected_shape = (angle_values.size, angle_values.size)
    if ground_truth.shape != expected_shape:
        raise ValueError("ground_truth_collision_map must match the angle grid")
    if joint_distances.shape != expected_shape:
        raise ValueError("joint_nn_distance_map must match the angle grid")
    if se2_distances.shape != expected_shape:
        raise ValueError("se2_nn_distance_map must match the angle grid")
    if not np.all(np.isfinite(joint_distances)):
        raise ValueError("joint_nn_distance_map must contain only finite values")
    if not np.all(np.isfinite(se2_distances)):
        raise ValueError("se2_nn_distance_map must contain only finite values")

    return angle_values, ground_truth, joint_distances, se2_distances


def _draw_ground_truth_background(
    axes: Axes,
    angle_values: np.ndarray,
    ground_truth_collision_map: np.ndarray,
) -> None:
    """한 axes에 실제 비충돌 및 충돌 영역을 같은 색으로 그린다."""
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


def _draw_predicted_boundary(
    axes: Axes,
    angle_values: np.ndarray,
    predicted_distance_map: np.ndarray,
    *,
    color: str,
) -> bool:
    """예측 거리에 양수와 음수가 모두 있으면 영수준 경계를 그린다."""
    contains_negative = bool(np.any(predicted_distance_map < 0.0))
    contains_positive = bool(np.any(predicted_distance_map > 0.0))
    if not (contains_negative and contains_positive):
        return False

    axes.contour(
        angle_values,
        angle_values,
        predicted_distance_map,
        levels=[0.0],
        colors=color,
        linewidths=1.5,
    )
    return True


def _configure_joint_axes(axes: Axes, angle_values: np.ndarray) -> None:
    """모든 경계 비교 패널에 같은 관절축과 pi 눈금을 적용한다."""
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


def plot_boundary_comparison(
    joint_angle_values: ArrayLike,
    ground_truth_collision_map: ArrayLike,
    joint_nn_distance_map: ArrayLike,
    se2_nn_distance_map: ArrayLike,
) -> tuple[Figure, np.ndarray]:
    """실제 충돌영역 위에서 JointNN과 SE2NN의 영수준 경계를 비교한다."""
    angle_values, ground_truth, joint_distances, se2_distances = (
        _validated_boundary_inputs(
            joint_angle_values,
            ground_truth_collision_map,
            joint_nn_distance_map,
            se2_nn_distance_map,
        )
    )
    figure, axes = plt.subplots(
        1,
        3,
        figsize=(15, 5.2),
        sharex=True,
        sharey=True,
    )

    for axes_item in axes:
        _draw_ground_truth_background(axes_item, angle_values, ground_truth)
        _configure_joint_axes(axes_item, angle_values)

    axes[0].set_ylabel(r"$q_2$")
    axes[0].set_title("Ground truth")
    axes[0].legend(
        handles=(
            Patch(
                facecolor=GROUND_TRUTH_COLORS[1],
                label="collision region",
            ),
        ),
        loc="upper right",
    )

    joint_boundary_drawn = _draw_predicted_boundary(
        axes[1],
        angle_values,
        joint_distances,
        color=JOINT_NN_COLOR,
    )
    axes[1].set_title("JointNN")
    if joint_boundary_drawn:
        axes[1].legend(
            handles=(
                Line2D(
                    [],
                    [],
                    color=JOINT_NN_COLOR,
                    linewidth=1.5,
                    label=r"predicted $\hat d=0$",
                ),
            ),
            loc="upper right",
        )

    se2_boundary_drawn = _draw_predicted_boundary(
        axes[2],
        angle_values,
        se2_distances,
        color=SE2_NN_COLOR,
    )
    axes[2].set_title("SE2NN")
    if se2_boundary_drawn:
        axes[2].legend(
            handles=(
                Line2D(
                    [],
                    [],
                    color=SE2_NN_COLOR,
                    linewidth=1.5,
                    label=r"predicted $\hat d=0$",
                ),
            ),
            loc="upper right",
        )

    figure.suptitle("Planar 2R collision-boundary comparison")
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))

    return figure, axes


def save_representation_comparison_figures(
    output_directory: str | Path = DEFAULT_OUTPUT_DIRECTORY,
) -> tuple[Path, Path]:
    """저장된 Stage 6 배열을 읽어 loss와 충돌 경계 PNG를 만든다."""
    output_path = Path(output_directory)
    history_path = output_path / "training_histories.npz"
    grid_path = output_path / "grid_predictions.npz"

    with np.load(history_path) as histories:
        loss_figure, _ = plot_loss_comparison(
            joint_nn_training_losses=histories["joint_nn_training_losses"],
            joint_nn_validation_losses=histories["joint_nn_validation_losses"],
            se2_nn_training_losses=histories["se2_nn_training_losses"],
            se2_nn_validation_losses=histories["se2_nn_validation_losses"],
        )

    with np.load(grid_path) as grid_results:
        boundary_figure, _ = plot_boundary_comparison(
            joint_angle_values=grid_results["joint_angle_values"],
            ground_truth_collision_map=grid_results[
                "ground_truth_collision_map"
            ],
            joint_nn_distance_map=grid_results["joint_nn"],
            se2_nn_distance_map=grid_results["se2_nn"],
        )

    loss_output_path = output_path / LOSS_FIGURE_NAME
    boundary_output_path = output_path / BOUNDARY_FIGURE_NAME
    loss_figure.savefig(loss_output_path, dpi=160, bbox_inches="tight")
    boundary_figure.savefig(boundary_output_path, dpi=160, bbox_inches="tight")
    plt.close(loss_figure)
    plt.close(boundary_figure)

    return loss_output_path, boundary_output_path


def main() -> None:
    """기본 Stage 6 결과 폴더에서 비교 그림 두 장을 저장한다."""
    loss_path, boundary_path = save_representation_comparison_figures()
    print(f"loss comparison: {loss_path}")
    print(f"boundary comparison: {boundary_path}")


if __name__ == "__main__":
    main()
