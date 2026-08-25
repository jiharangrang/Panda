"""평면 충돌 장면이 상태에 맞게 생성되는지 확인한다."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgba
from matplotlib.patches import Polygon

from snu_alcd.collision.planar_circle import CircleObstacle
from snu_alcd.kinematics.planar_2r import forward_kinematics
from snu_alcd.visualization.planar_collision import plot_planar_collision_scene


def test_requested_scene_is_drawn_as_collision_free() -> None:
    """지정한 예제 자세는 파란 링크와 양의 최소거리로 표시된다."""
    joint_positions = forward_kinematics(
        joint_angles=np.deg2rad([30.0, 60.0]),
        link_lengths=[1.0, 0.8],
    )
    obstacles = [CircleObstacle(center=(0.5, 1.0), radius=0.25)]

    figure, axes = plot_planar_collision_scene(joint_positions, obstacles)
    figure.canvas.draw()

    link_body = next(
        patch for patch in axes.patches if isinstance(patch, Polygon)
    )
    np.testing.assert_allclose(link_body.get_facecolor(), to_rgba("tab:blue", 0.75))
    assert "d = +0.0660 (collision-free)" in axes.get_title()

    plt.close(figure)


def test_overlapping_scene_is_drawn_as_collision() -> None:
    """장애물과 겹친 링크는 빨간색과 음의 거리로 표시된다."""
    joint_positions = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [1.5, 0.0],
        ]
    )
    obstacles = [CircleObstacle(center=(0.5, 0.2), radius=0.25)]

    figure, axes = plot_planar_collision_scene(joint_positions, obstacles)
    figure.canvas.draw()

    link_body = next(
        patch for patch in axes.patches if isinstance(patch, Polygon)
    )
    np.testing.assert_allclose(link_body.get_facecolor(), to_rgba("tab:red", 0.75))
    assert "d = -0.1000 (collision)" in axes.get_title()

    plt.close(figure)
