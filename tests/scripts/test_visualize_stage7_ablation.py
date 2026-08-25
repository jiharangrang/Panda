"""저장된 Stage 7 ablation 결과 시각화 테스트."""

import importlib.util
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

from snu_alcd.models.joint_nn import JointNN
from snu_alcd.models.se2_nn import SE2NN


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = (
    PROJECT_ROOT / "scripts" / "planar_2r" / "visualize_stage7_ablation.py"
)
MODULE_NAME = "visualize_stage7_ablation"
MODULE_SPEC = importlib.util.spec_from_file_location(MODULE_NAME, SCRIPT_PATH)
if MODULE_SPEC is None or MODULE_SPEC.loader is None:
    raise RuntimeError(f"failed to load Stage 7 visualization: {SCRIPT_PATH}")
VISUALIZATION_MODULE = importlib.util.module_from_spec(MODULE_SPEC)
sys.modules[MODULE_NAME] = VISUALIZATION_MODULE
MODULE_SPEC.loader.exec_module(VISUALIZATION_MODULE)

CONDITION_NAMES = VISUALIZATION_MODULE.CONDITION_NAMES
plot_ablation_metrics = VISUALIZATION_MODULE.plot_ablation_metrics
plot_training_data_distribution = (
    VISUALIZATION_MODULE.plot_training_data_distribution
)
plot_collision_boundary_ablation = (
    VISUALIZATION_MODULE.plot_collision_boundary_ablation
)
save_stage7_ablation_figures = (
    VISUALIZATION_MODULE.save_stage7_ablation_figures
)


def _example_metrics_payload(hidden_dimensions: tuple[int, ...] = (8,)) -> dict:
    """네 조건과 환경을 포함하는 작은 저장 JSON 예시."""
    values = {
        "joint_none": (0.01, 0.95, 0.98, 0.88, 0.92, 0.15),
        "joint_active": (0.02, 0.98, 0.99, 0.95, 0.97, 0.90),
        "link_pose_none": (0.005, 0.98, 0.995, 0.94, 0.97, 0.15),
        "link_pose_active": (0.01, 0.995, 0.999, 0.98, 0.995, 0.96),
    }
    conditions = {}
    for name, metrics in values.items():
        conditions[name] = {
            "representation": "joint" if name.startswith("joint") else "link_pose",
            "training_procedure": "none" if name.endswith("none") else "active",
            "metrics": {
                "test_mse": metrics[0],
                "test_collision_accuracy": metrics[1],
                "test_collision_auroc": metrics[2],
                "near_boundary_test_accuracy": metrics[3],
                "near_boundary_test_auroc": metrics[4],
                "final_training_near_boundary_ratio": metrics[5],
            },
        }

    return {
        "protocol": {
            "hidden_dimensions": list(hidden_dimensions),
            "near_boundary_distance": 0.1,
        },
        "environment": {
            "link_lengths": [1.0, 0.8],
            "obstacles": [
                {"center": [-0.25, -1.0], "radius": 0.5},
                {"center": [0.5, 1.0], "radius": 0.25},
            ],
        },
        "conditions": conditions,
    }


def test_metric_plot_has_six_panels_and_two_procedure_bars_per_model() -> None:
    """여섯 지표 패널마다 Joint/LinkPose의 none/active를 표시한다."""
    figure, axes = plot_ablation_metrics(_example_metrics_payload())
    figure.canvas.draw()

    assert axes.shape == (2, 3)
    assert [axes_item.get_title() for axes_item in axes.ravel()] == [
        "Test MSE",
        "Accuracy",
        "AUROC",
        "near-Accuracy",
        "near-AUROC",
        "Near-data ratio",
    ]
    assert all(len(axes_item.patches) == 4 for axes_item in axes.ravel())
    assert axes[0, 0].get_yscale() == "log"

    plt.close(figure)


def test_distribution_plot_avoids_duplicate_none_panels() -> None:
    """공유 D0와 두 active 최종 데이터만 세 패널에 표시한다."""
    angle_values = np.linspace(0.0, 2.0 * np.pi, 9)
    q1_grid, q2_grid = np.meshgrid(angle_values, angle_values)
    collision_map = q1_grid + q2_grid <= 2.0 * np.pi
    joint_angles = np.column_stack(
        (
            np.linspace(0.0, 2.0 * np.pi, 12),
            np.linspace(2.0 * np.pi, 0.0, 12),
        )
    )
    distances = np.linspace(-0.4, 0.4, 12)[:, None]

    figure, axes = plot_training_data_distribution(
        angle_values,
        collision_map,
        initial_joint_angles=joint_angles,
        initial_distances=distances,
        joint_active_joint_angles=joint_angles,
        joint_active_distances=distances,
        link_pose_active_joint_angles=joint_angles,
        link_pose_active_distances=distances,
        near_boundary_distance=0.1,
    )
    figure.canvas.draw()

    assert axes.shape == (3,)
    assert axes[0].get_title().startswith("Initial $D_0$")
    assert axes[1].get_title().startswith("Joint-active")
    assert axes[2].get_title().startswith("LinkPose-active")
    assert all(len(axes_item.images) == 1 for axes_item in axes)
    assert all(len(axes_item.collections) >= 3 for axes_item in axes)

    plt.close(figure)


def test_boundary_plot_uses_four_equal_configuration_space_panels() -> None:
    """네 모델의 영수준 경계를 동일한 2x2 관절공간에 그린다."""
    angle_values = np.linspace(0.0, 2.0 * np.pi, 9)
    q1_grid, q2_grid = np.meshgrid(angle_values, angle_values)
    collision_map = q1_grid + q2_grid <= 2.0 * np.pi
    predicted_maps = {
        name: q1_grid + q2_grid - (1.8 + 0.05 * index) * np.pi
        for index, name in enumerate(CONDITION_NAMES)
    }

    figure, axes = plot_collision_boundary_ablation(
        angle_values,
        collision_map,
        predicted_maps,
    )
    figure.canvas.draw()

    assert axes.shape == (2, 2)
    assert [axes_item.get_title() for axes_item in axes.ravel()] == [
        "JointNN - none",
        "JointNN - active",
        "SE2NN - none",
        "SE2NN - active",
    ]
    assert all(len(axes_item.images) == 1 for axes_item in axes.ravel())
    assert all(len(axes_item.collections) >= 2 for axes_item in axes.ravel())

    plt.close(figure)


def _save_example_models(output_directory: Path) -> None:
    """저장 함수 테스트용 작은 JointNN 및 SE2NN checkpoint를 만든다."""
    torch.manual_seed(0)
    for condition_name in CONDITION_NAMES:
        if condition_name.startswith("joint"):
            model = JointNN(input_dimension=2, hidden_dimensions=(8,))
        else:
            model = SE2NN(link_lengths=(1.0, 0.8), hidden_dimensions=(8,))
        torch.save(
            {"model_state_dict": model.state_dict()},
            output_directory / f"{condition_name}.pt",
        )


def test_saved_results_create_three_readable_png_files(tmp_path: Path) -> None:
    """JSON, 데이터와 네 checkpoint에서 실제 PNG 세 장을 생성한다."""
    metrics_payload = _example_metrics_payload()
    with (tmp_path / "ablation_metrics.json").open(
        "w",
        encoding="utf-8",
    ) as metrics_file:
        json.dump(metrics_payload, metrics_file)

    random_generator = np.random.default_rng(0)
    initial_angles = random_generator.uniform(0.0, 2.0 * np.pi, size=(20, 2))
    initial_distances = random_generator.uniform(-0.5, 0.5, size=(20, 1))
    np.savez_compressed(
        tmp_path / "initial_training_dataset.npz",
        joint_angles=initial_angles,
        distances=initial_distances,
    )
    np.savez_compressed(
        tmp_path / "final_training_datasets.npz",
        joint_active_joint_angles=initial_angles,
        joint_active_distances=initial_distances,
        link_pose_active_joint_angles=initial_angles,
        link_pose_active_distances=initial_distances,
    )
    _save_example_models(tmp_path)

    output_paths = save_stage7_ablation_figures(
        tmp_path,
        grid_point_count=9,
        inference_batch_size=16,
        device="cpu",
    )

    assert tuple(path.name for path in output_paths) == (
        "ablation_metrics.png",
        "training_data_distribution.png",
        "collision_boundary_ablation.png",
    )
    for output_path in output_paths:
        assert output_path.is_file()
        assert plt.imread(output_path).size > 0
