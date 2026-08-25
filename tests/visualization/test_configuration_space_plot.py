"""Configuration-space 충돌 영역을 그리는 기능의 테스트."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from snu_alcd.visualization.planar_configuration_space import (
    OBSTACLE_A,
    OBSTACLE_B,
    _collision_class_map,
    plot_planar_configuration_space,
)


def test_collision_sources_use_distinct_class_values() -> None:
    """비충돌, A 충돌, B 충돌은 서로 다른 값으로 보존된다."""
    collision_masks = np.array(
        [
            [[False, True, False]],
            [[False, False, True]],
        ]
    )

    collision_classes = _collision_class_map(collision_masks)

    expected = np.array(
        [
            [0, OBSTACLE_A, OBSTACLE_B],
        ],
        dtype=np.uint8,
    )
    np.testing.assert_array_equal(collision_classes, expected)


def test_plot_contains_no_distance_colorbar_or_boundary_line() -> None:
    """그래프에는 이진 음영 영역과 범례만 있고 추가 축이나 선은 없다."""
    angle_values = np.linspace(0.0, 2.0 * np.pi, 2)
    collision_masks = np.zeros((2, 2, 2), dtype=bool)

    figure, axes = plot_planar_configuration_space(
        q1_values=angle_values,
        q2_values=angle_values,
        collision_masks=collision_masks,
    )
    figure.canvas.draw()

    assert len(figure.axes) == 1
    assert len(axes.lines) == 0
    assert axes.get_legend() is not None

    plt.close(figure)
