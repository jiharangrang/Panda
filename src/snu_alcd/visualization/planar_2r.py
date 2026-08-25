"""평면 2R 로봇 자세 시각화."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.typing import ArrayLike


def plot_planar_2r(joint_positions: ArrayLike) -> tuple[Figure, Axes]:
    """계산된 베이스, 팔꿈치, 말단 좌표를 선과 점으로 그린다."""
    positions = np.asarray(joint_positions, dtype=float)

    if positions.shape != (3, 2):
        raise ValueError("joint_positions must have shape (3, 2)")
    if not np.all(np.isfinite(positions)):
        raise ValueError("joint_positions must contain only finite values")

    figure, axes = plt.subplots(figsize=(6, 6))

    axes.plot(
        positions[:, 0],
        positions[:, 1],
        color="tab:blue",
        linewidth=4,
        marker="o",
        markersize=9,
    )

    point_labels = ("p0", "p1", "p2")
    for label, position in zip(point_labels, positions):
        axes.annotate(
            label,
            position,
            xytext=(8, 8),
            textcoords="offset points",
        )

    first_link_length = np.linalg.norm(positions[1] - positions[0])
    second_link_length = np.linalg.norm(positions[2] - positions[1])
    maximum_reach = first_link_length + second_link_length
    margin = max(0.2, 0.15 * maximum_reach)
    plot_limit = maximum_reach + margin

    axes.set_xlim(-plot_limit, plot_limit)
    axes.set_ylim(-plot_limit, plot_limit)
    axes.set_aspect("equal")
    axes.set_xlabel("x")
    axes.set_ylabel("y")
    axes.set_title("Planar 2R forward kinematics")
    axes.grid(True, alpha=0.3)

    return figure, axes
