"""두 원형 장애물의 configuration-space 충돌 영역 시각화."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from numpy.typing import ArrayLike


FREE = 0
OBSTACLE_A = 1
OBSTACLE_B = 2

REGION_COLORS = (
    "white",
    "#bdbdbd",
    "#737373",
)


def _collision_class_map(collision_masks: ArrayLike) -> np.ndarray:
    """A, B 마스크를 비충돌/A/B의 세 값으로 합친다."""
    masks = np.asarray(collision_masks, dtype=bool)

    if masks.ndim != 3 or masks.shape[0] != 2:
        raise ValueError("collision_masks must have shape (2, q2_count, q1_count)")

    collision_classes = np.full(masks.shape[1:], FREE, dtype=np.uint8)
    collision_classes[masks[0]] = OBSTACLE_A
    collision_classes[masks[1]] = OBSTACLE_B

    return collision_classes


def plot_planar_configuration_space(
    q1_values: ArrayLike,
    q2_values: ArrayLike,
    collision_masks: ArrayLike,
) -> tuple[Figure, Axes]:
    """충돌 원인 A와 B를 서로 다른 회색으로 표시한다."""
    q1_array = np.asarray(q1_values, dtype=float)
    q2_array = np.asarray(q2_values, dtype=float)
    collision_classes = _collision_class_map(collision_masks)

    if q1_array.ndim != 1 or q2_array.ndim != 1:
        raise ValueError("q1_values and q2_values must be one-dimensional arrays")
    if collision_classes.shape != (q2_array.size, q1_array.size):
        raise ValueError("collision mask dimensions must match q2 and q1 values")
    if q1_array.size < 2 or q2_array.size < 2:
        raise ValueError("each angle axis must contain at least two values")

    color_map = ListedColormap(REGION_COLORS)
    color_norm = BoundaryNorm(np.arange(-0.5, 3.5, 1.0), color_map.N)
    figure, axes = plt.subplots(figsize=(7, 7))

    axes.imshow(
        collision_classes,
        origin="lower",
        extent=(q1_array[0], q1_array[-1], q2_array[0], q2_array[-1]),
        interpolation="nearest",
        cmap=color_map,
        norm=color_norm,
        aspect="equal",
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
    axes.set_title("Planar 2R configuration space")
    axes.legend(
        handles=(
            Patch(facecolor=REGION_COLORS[FREE], edgecolor="black", label="free"),
            Patch(facecolor=REGION_COLORS[OBSTACLE_A], label="obstacle A"),
            Patch(facecolor=REGION_COLORS[OBSTACLE_B], label="obstacle B"),
        ),
        loc="upper right",
    )
    figure.tight_layout()

    return figure, axes
