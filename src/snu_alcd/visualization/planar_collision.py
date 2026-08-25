"""평면 로봇과 원형 장애물의 충돌거리 장면 시각화."""

from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Polygon
from numpy.typing import ArrayLike, NDArray

from snu_alcd.collision.planar_circle import (
    DEFAULT_LINK_RADIUS,
    CircleObstacle,
    pairwise_collision_distances,
)
from snu_alcd.geometry.planar.point_segment import closest_point_on_segment


def _add_capsule(
    axes: Axes,
    segment_start: NDArray[np.float64],
    segment_end: NDArray[np.float64],
    radius: float,
    color: str,
    label: str | None = None,
) -> None:
    """선분 양 끝의 원과 가운데 직사각형으로 capsule을 그린다."""
    direction = segment_end - segment_start
    length = float(np.linalg.norm(direction))

    if length == 0.0:
        axes.add_patch(
            Circle(
                segment_start,
                radius,
                facecolor=color,
                edgecolor=color,
                alpha=0.75,
                label=label,
            )
        )
        return

    unit_normal = np.array([-direction[1], direction[0]]) / length
    radius_offset = radius * unit_normal
    body_vertices = np.array(
        [
            segment_start + radius_offset,
            segment_end + radius_offset,
            segment_end - radius_offset,
            segment_start - radius_offset,
        ]
    )

    axes.add_patch(
        Polygon(
            body_vertices,
            closed=True,
            facecolor=color,
            edgecolor=color,
            alpha=0.75,
            label=label,
        )
    )
    axes.add_patch(
        Circle(
            segment_start,
            radius,
            facecolor=color,
            edgecolor=color,
            alpha=0.75,
        )
    )
    axes.add_patch(
        Circle(
            segment_end,
            radius,
            facecolor=color,
            edgecolor=color,
            alpha=0.75,
        )
    )


def _surface_gap_points(
    centerline_point: NDArray[np.float64],
    obstacle: CircleObstacle,
    link_radius: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """최근접 방향에 있는 링크 표면점과 장애물 표면점을 반환한다."""
    obstacle_center = np.asarray(obstacle.center, dtype=float)
    centerline_to_center = obstacle_center - centerline_point
    centerline_distance = float(np.linalg.norm(centerline_to_center))

    if centerline_distance == 0.0:
        direction = np.array([1.0, 0.0])
    else:
        direction = centerline_to_center / centerline_distance

    link_surface_point = centerline_point + link_radius * direction
    obstacle_surface_point = obstacle_center - obstacle.radius * direction

    return link_surface_point, obstacle_surface_point


def plot_planar_collision_scene(
    joint_positions: ArrayLike,
    obstacles: Sequence[CircleObstacle],
    link_radius: float = DEFAULT_LINK_RADIUS,
) -> tuple[Figure, Axes]:
    """capsule 링크, 원형 장애물, 최근접 거리와 충돌 상태를 그린다."""
    positions = np.asarray(joint_positions, dtype=float)
    obstacle_list = tuple(obstacles)
    distances = pairwise_collision_distances(
        joint_positions=positions,
        obstacles=obstacle_list,
        link_radius=link_radius,
    )

    nearest_flat_index = int(np.argmin(distances))
    nearest_link_index, nearest_obstacle_index = np.unravel_index(
        nearest_flat_index,
        distances.shape,
    )
    minimum_distance = float(distances[nearest_link_index, nearest_obstacle_index])
    is_collision = minimum_distance < 0.0
    link_color = "tab:red" if is_collision else "tab:blue"

    figure, axes = plt.subplots(figsize=(7, 7))

    for link_index in range(positions.shape[0] - 1):
        _add_capsule(
            axes=axes,
            segment_start=positions[link_index],
            segment_end=positions[link_index + 1],
            radius=link_radius,
            color=link_color,
            label="capsule links" if link_index == 0 else None,
        )

    axes.scatter(
        positions[:, 0],
        positions[:, 1],
        color="black",
        s=28,
        zorder=5,
    )
    for point_index, position in enumerate(positions):
        point_label = f"p{point_index}"
        axes.annotate(
            point_label,
            position,
            xytext=(7, 7),
            textcoords="offset points",
        )

    for obstacle_index, obstacle in enumerate(obstacle_list):
        axes.add_patch(
            Circle(
                obstacle.center,
                obstacle.radius,
                facecolor="tab:orange",
                edgecolor="darkorange",
                alpha=0.45,
                label="circle obstacles" if obstacle_index == 0 else None,
            )
        )
        axes.scatter(
            obstacle.center[0],
            obstacle.center[1],
            color="darkorange",
            marker="x",
            s=50,
            zorder=5,
        )

    nearest_obstacle = obstacle_list[nearest_obstacle_index]
    centerline_point = closest_point_on_segment(
        point=nearest_obstacle.center,
        segment_start=positions[nearest_link_index],
        segment_end=positions[nearest_link_index + 1],
    )
    link_surface_point, obstacle_surface_point = _surface_gap_points(
        centerline_point=centerline_point,
        obstacle=nearest_obstacle,
        link_radius=link_radius,
    )
    axes.plot(
        [link_surface_point[0], obstacle_surface_point[0]],
        [link_surface_point[1], obstacle_surface_point[1]],
        color="black",
        linestyle="--",
        linewidth=1.5,
        marker="o",
        markersize=4,
        label="nearest surface gap",
        zorder=6,
    )
    gap_midpoint = 0.5 * (link_surface_point + obstacle_surface_point)
    axes.annotate(
        f"d = {minimum_distance:+.4f}",
        gap_midpoint,
        xytext=(6, 6),
        textcoords="offset points",
        fontweight="bold",
    )

    link_lengths = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    maximum_reach = float(np.sum(link_lengths)) + link_radius
    obstacle_extent = max(
        max(abs(obstacle.center[0]), abs(obstacle.center[1])) + obstacle.radius
        for obstacle in obstacle_list
    )
    scene_extent = max(maximum_reach, obstacle_extent)
    plot_limit = scene_extent + max(0.2, 0.15 * scene_extent)

    status = "collision" if is_collision else "collision-free"
    axes.set_xlim(-plot_limit, plot_limit)
    axes.set_ylim(-plot_limit, plot_limit)
    axes.set_aspect("equal")
    axes.set_xlabel("x")
    axes.set_ylabel("y")
    axes.set_title(
        f"Planar 2R collision scene: d = {minimum_distance:+.4f} ({status})"
    )
    axes.grid(True, alpha=0.3)
    axes.legend(loc="upper right")

    return figure, axes
