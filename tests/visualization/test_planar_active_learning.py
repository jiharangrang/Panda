"""2R active learning 진행 과정 시각화 테스트."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from snu_alcd.visualization.planar_active_learning import (
    PlanarActiveLearningSnapshot,
    plot_active_learning_accuracy,
    plot_active_learning_progress,
    plot_boundary_sampling_density,
)


def _example_grid() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """예측 경계가 q1=pi인 작은 configuration-space 격자를 만든다."""
    angle_values = np.linspace(0.0, 2.0 * np.pi, 5)
    q1_grid, _ = np.meshgrid(angle_values, angle_values)
    predicted_distances = q1_grid - np.pi
    collision_map = predicted_distances <= 0.0
    return angle_values, predicted_distances, collision_map, q1_grid


def _example_snapshot(
    iteration: int,
    predicted_distance_map: np.ndarray,
) -> PlanarActiveLearningSnapshot:
    """충돌점과 비충돌점을 모두 포함한 snapshot을 만든다."""
    return PlanarActiveLearningSnapshot(
        iteration=iteration,
        training_joint_angles=np.array(
            [
                [0.5 * np.pi, 0.5 * np.pi],
                [1.5 * np.pi, 1.5 * np.pi],
            ]
        ),
        training_distances=np.array([[-0.1], [0.1]]),
        predicted_distance_map=predicted_distance_map,
    )


def test_target_density_is_highest_on_predicted_zero_boundary() -> None:
    """식 (9)의 target density는 예측 거리가 0인 격자에서 1이다."""
    angle_values, predicted_distances, _, _ = _example_grid()

    figure, axes = plot_boundary_sampling_density(
        q1_values=angle_values,
        q2_values=angle_values,
        predicted_distance_map=predicted_distances,
        sigma_e=0.1,
    )
    figure.canvas.draw()

    density_map = np.asarray(axes.images[0].get_array())
    assert density_map.shape == (5, 5)
    np.testing.assert_allclose(density_map[:, 2], 1.0)
    assert np.all(density_map[:, 0] < density_map[:, 2])

    plt.close(figure)


def test_progress_plot_contains_three_snapshots_and_ratio_curve() -> None:
    """진행 그림은 세 상태와 경계 근처 비율을 2x2 axes에 그린다."""
    angle_values, predicted_distances, collision_map, _ = _example_grid()
    snapshots = [
        _example_snapshot(iteration, predicted_distances)
        for iteration in (0, 20, 50)
    ]

    figure, axes = plot_active_learning_progress(
        q1_values=angle_values,
        q2_values=angle_values,
        ground_truth_collision_map=collision_map,
        snapshots=snapshots,
        near_boundary_iterations=[0, 20, 50],
        near_boundary_ratios=[0.1, 0.6, 0.9],
    )
    figure.canvas.draw()

    assert axes.shape == (2, 2)
    assert [axes.ravel()[index].get_title() for index in range(3)] == [
        "active iteration 0",
        "active iteration 20",
        "active iteration 50",
    ]
    for snapshot_axes in axes.ravel()[:3]:
        assert len(snapshot_axes.images) == 1
        assert len(snapshot_axes.collections) >= 3
    np.testing.assert_array_equal(
        axes.ravel()[3].lines[0].get_ydata(),
        [0.1, 0.6, 0.9],
    )

    plt.close(figure)


def test_accuracy_plot_draws_overall_and_near_boundary_lines() -> None:
    """전체 및 경계 근처 validation 정확도는 서로 다른 두 선이다."""
    figure, axes = plot_active_learning_accuracy(
        iterations=[0, 1, 2],
        collision_accuracies=[0.90, 0.92, 0.94],
        near_boundary_accuracies=[0.70, 0.78, 0.85],
    )
    figure.canvas.draw()

    legend_labels = [text.get_text() for text in axes.get_legend().get_texts()]
    assert len(axes.lines) == 2
    assert legend_labels == [
        "validation collision accuracy",
        "near-boundary validation accuracy",
    ]

    plt.close(figure)


def test_progress_plot_requires_exactly_three_snapshots() -> None:
    """2x2 진행 그림에는 정확히 세 snapshot이 필요하다."""
    angle_values, predicted_distances, collision_map, _ = _example_grid()

    with pytest.raises(ValueError, match="exactly three"):
        plot_active_learning_progress(
            q1_values=angle_values,
            q2_values=angle_values,
            ground_truth_collision_map=collision_map,
            snapshots=[_example_snapshot(0, predicted_distances)],
            near_boundary_iterations=[0],
            near_boundary_ratios=[0.1],
        )


def test_accuracy_values_must_be_between_zero_and_one() -> None:
    """정확도 그래프는 0부터 1 사이 값만 허용한다."""
    with pytest.raises(ValueError, match=r"range \[0, 1\]"):
        plot_active_learning_accuracy(
            iterations=[0, 1],
            collision_accuracies=[0.9, 1.1],
            near_boundary_accuracies=[0.7, 0.8],
        )
