"""JointNN 학습 결과 시각화 테스트."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from snu_alcd.visualization.planar_learning import (
    plot_planar_learning_result,
    plot_training_loss,
)


def test_training_loss_uses_one_point_per_epoch() -> None:
    """Loss 그래프의 x축은 1부터 시작하는 epoch 번호이다."""
    loss_history = [0.8, 0.4, 0.2]

    figure, axes = plot_training_loss(loss_history)
    figure.canvas.draw()

    assert len(axes.lines) == 1
    np.testing.assert_array_equal(axes.lines[0].get_xdata(), [1, 2, 3])
    np.testing.assert_allclose(axes.lines[0].get_ydata(), loss_history)

    plt.close(figure)


def test_training_and_validation_losses_are_drawn_as_two_lines() -> None:
    """Training과 validation MSE는 같은 epoch 축의 서로 다른 선이다."""
    figure, axes = plot_training_loss(
        training_loss_history=[0.8, 0.4, 0.2],
        validation_loss_history=[0.9, 0.5, 0.3],
    )
    figure.canvas.draw()

    legend_labels = [text.get_text() for text in axes.get_legend().get_texts()]
    assert len(axes.lines) == 2
    assert legend_labels == ["training MSE", "validation MSE"]

    plt.close(figure)


def test_learning_result_contains_collision_map_boundary_and_training_points() -> None:
    """실제 음영, 예측 0 경계, 학습 데이터 점을 한 그래프에 그린다."""
    angle_values = np.linspace(0.0, 2.0 * np.pi, 5)
    q1_grid, _ = np.meshgrid(angle_values, angle_values)
    collision_map = q1_grid <= np.pi
    predicted_distance_map = q1_grid - np.pi
    training_joint_angles = np.array(
        [
            [np.pi / 2.0, np.pi / 2.0],
            [3.0 * np.pi / 2.0, np.pi],
        ]
    )

    figure, axes = plot_planar_learning_result(
        q1_values=angle_values,
        q2_values=angle_values,
        ground_truth_collision_map=collision_map,
        predicted_distance_map=predicted_distance_map,
        training_joint_angles=training_joint_angles,
    )
    figure.canvas.draw()

    legend_labels = [text.get_text() for text in axes.get_legend().get_texts()]
    assert len(axes.images) == 1
    assert "ground-truth collision" in legend_labels
    assert "JointNN predicted boundary" in legend_labels
    assert "training data" in legend_labels

    plt.close(figure)


def test_predicted_map_shape_must_match_the_joint_grid() -> None:
    """예측 거리 지도의 행과 열이 관절각 격자와 다르면 오류가 난다."""
    angle_values = np.linspace(0.0, 2.0 * np.pi, 5)
    collision_map = np.zeros((5, 5), dtype=bool)
    wrong_predicted_map = np.zeros((4, 5))

    with pytest.raises(ValueError, match="must match the q2 by q1 grid"):
        plot_planar_learning_result(
            q1_values=angle_values,
            q2_values=angle_values,
            ground_truth_collision_map=collision_map,
            predicted_distance_map=wrong_predicted_map,
        )
