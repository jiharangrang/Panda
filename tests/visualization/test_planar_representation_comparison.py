"""JointNN과 SE2NN 비교 시각화의 구성과 저장 테스트."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from snu_alcd.visualization.planar_representation_comparison import (
    BOUNDARY_FIGURE_NAME,
    LOSS_FIGURE_NAME,
    plot_boundary_comparison,
    plot_loss_comparison,
    save_representation_comparison_figures,
)


def test_loss_comparison_uses_shared_epochs_and_logarithmic_axes() -> None:
    """Training과 validation 패널은 같은 epoch에서 두 모델을 비교한다."""
    figure, axes = plot_loss_comparison(
        joint_nn_training_losses=[0.8, 0.4, 0.2],
        joint_nn_validation_losses=[0.9, 0.5, 0.3],
        se2_nn_training_losses=[0.7, 0.2, 0.05],
        se2_nn_validation_losses=[0.8, 0.3, 0.08],
    )
    figure.canvas.draw()

    assert axes.shape == (2,)
    for axes_item in axes:
        assert len(axes_item.lines) == 2
        assert axes_item.get_yscale() == "log"
        np.testing.assert_array_equal(axes_item.lines[0].get_xdata(), [1, 2, 3])

    plt.close(figure)


def test_boundary_comparison_uses_three_equal_joint_space_panels() -> None:
    """실제 지도와 두 예측 경계가 같은 관절축의 세 패널에 그려진다."""
    angle_values = np.linspace(0.0, 2.0 * np.pi, 9)
    q1_grid, q2_grid = np.meshgrid(angle_values, angle_values)
    ground_truth = q1_grid + q2_grid <= 2.0 * np.pi
    joint_distances = q1_grid + q2_grid - 1.8 * np.pi
    se2_distances = q1_grid + q2_grid - 2.0 * np.pi

    figure, axes = plot_boundary_comparison(
        joint_angle_values=angle_values,
        ground_truth_collision_map=ground_truth,
        joint_nn_distance_map=joint_distances,
        se2_nn_distance_map=se2_distances,
    )
    figure.canvas.draw()

    assert axes.shape == (3,)
    assert [axes_item.get_title() for axes_item in axes] == [
        "Ground truth",
        "JointNN",
        "SE2NN",
    ]
    for axes_item in axes:
        assert len(axes_item.images) == 1
        np.testing.assert_allclose(
            axes_item.get_xlim(),
            (0.0, 2.0 * np.pi),
        )
        np.testing.assert_allclose(
            axes_item.get_ylim(),
            (0.0, 2.0 * np.pi),
        )
    assert len(axes[1].collections) > 0
    assert len(axes[2].collections) > 0

    plt.close(figure)


def test_boundary_map_shape_must_match_angle_grid() -> None:
    """예측 지도 크기가 관절축과 다르면 그림을 만들지 않는다."""
    angle_values = np.linspace(0.0, 2.0 * np.pi, 5)
    collision_map = np.zeros((5, 5), dtype=bool)

    with pytest.raises(ValueError, match="must match the angle grid"):
        plot_boundary_comparison(
            joint_angle_values=angle_values,
            ground_truth_collision_map=collision_map,
            joint_nn_distance_map=np.zeros((4, 5)),
            se2_nn_distance_map=np.zeros((5, 5)),
        )


def test_saved_stage6_arrays_create_two_readable_png_files(tmp_path: Path) -> None:
    """결과 폴더의 NPZ 두 개를 읽어 실제 PNG 두 장을 저장한다."""
    epochs = 4
    angle_values = np.linspace(0.0, 2.0 * np.pi, 7)
    q1_grid, q2_grid = np.meshgrid(angle_values, angle_values)
    ground_truth = q1_grid + q2_grid <= 2.0 * np.pi

    np.savez_compressed(
        tmp_path / "training_histories.npz",
        joint_nn_training_losses=np.linspace(0.8, 0.2, epochs),
        joint_nn_validation_losses=np.linspace(0.9, 0.3, epochs),
        se2_nn_training_losses=np.linspace(0.7, 0.05, epochs),
        se2_nn_validation_losses=np.linspace(0.8, 0.08, epochs),
    )
    np.savez_compressed(
        tmp_path / "grid_predictions.npz",
        joint_angle_values=angle_values,
        ground_truth_collision_map=ground_truth,
        joint_nn=q1_grid + q2_grid - 1.8 * np.pi,
        se2_nn=q1_grid + q2_grid - 2.0 * np.pi,
    )

    loss_path, boundary_path = save_representation_comparison_figures(tmp_path)

    assert loss_path == tmp_path / LOSS_FIGURE_NAME
    assert boundary_path == tmp_path / BOUNDARY_FIGURE_NAME
    assert loss_path.is_file()
    assert boundary_path.is_file()
    assert plt.imread(loss_path).size > 0
    assert plt.imread(boundary_path).size > 0
