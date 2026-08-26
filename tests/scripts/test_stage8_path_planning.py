"""저장된 두 SE2NN의 단일 경로 비교 실험 테스트."""

import importlib.util
import json
import math
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch

from snu_alcd.models.se2_nn import SE2NN
from snu_alcd.planning import PathOptimizationSettings


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = (
    PROJECT_ROOT / "scripts" / "planar_2r" / "run_stage8_path_planning.py"
)
MODULE_NAME = "run_stage8_path_planning"
MODULE_SPEC = importlib.util.spec_from_file_location(MODULE_NAME, SCRIPT_PATH)
if MODULE_SPEC is None or MODULE_SPEC.loader is None:
    raise RuntimeError(f"failed to load Stage 8 script: {SCRIPT_PATH}")
STAGE8_MODULE = importlib.util.module_from_spec(MODULE_SPEC)
sys.modules[MODULE_NAME] = STAGE8_MODULE
MODULE_SPEC.loader.exec_module(STAGE8_MODULE)

MODEL_CONDITIONS = STAGE8_MODULE.MODEL_CONDITIONS
plot_path_planning_comparison = STAGE8_MODULE.plot_path_planning_comparison
run_stage8_path_planning = STAGE8_MODULE.run_stage8_path_planning


@pytest.fixture()
def fake_stage7_output(tmp_path: Path) -> Path:
    """작은 SE2NN 두 개와 Stage 7 형식의 환경 JSON을 저장한다."""
    output_directory = tmp_path / "stage7"
    output_directory.mkdir()
    hidden_dimensions = (8,)
    conditions = {
        "link_pose_none": {
            "representation": "link_pose",
            "training_procedure": "none",
            "metrics": {},
        },
        "link_pose_active": {
            "representation": "link_pose",
            "training_procedure": "active",
            "metrics": {},
        },
    }
    payload = {
        "protocol": {"hidden_dimensions": list(hidden_dimensions)},
        "environment": {
            "link_lengths": [1.0, 0.8],
            "obstacles": [
                {"center": [-0.25, -1.0], "radius": 0.5},
                {"center": [0.5, 1.0], "radius": 0.25},
            ],
        },
        "conditions": conditions,
    }
    with (output_directory / "ablation_metrics.json").open(
        "w",
        encoding="utf-8",
    ) as metrics_file:
        json.dump(payload, metrics_file)

    for seed, condition_name in enumerate(MODEL_CONDITIONS.values()):
        torch.manual_seed(seed)
        model = SE2NN(
            link_lengths=[1.0, 0.8],
            hidden_dimensions=hidden_dimensions,
        )
        torch.save(
            {
                "condition": condition_name,
                "model_state_dict": model.state_dict(),
                "link_lengths": [1.0, 0.8],
                "hidden_dimensions": hidden_dimensions,
            },
            output_directory / f"{condition_name}.pt",
        )

    return output_directory


@pytest.fixture()
def small_stage8_result(
    fake_stage7_output: Path,
    tmp_path: Path,
) -> tuple[object, Path]:
    """작은 waypoint, 반복 및 grid 설정으로 두 모델을 실행한다."""
    output_directory = tmp_path / "stage8"
    result = run_stage8_path_planning(
        stage7_output_directory=fake_stage7_output,
        output_directory=output_directory,
        optimization_settings=PathOptimizationSettings(
            number_of_waypoints=9,
            iterations=3,
            learning_rate=1e-2,
        ),
        validation_samples_per_segment=3,
        grid_point_count=21,
    )

    return result, output_directory


def test_only_uniform_and_active_link_pose_conditions_are_compared(
    small_stage8_result: tuple[object, Path],
) -> None:
    """JointNN 없이 link-pose none/active 두 조건만 표시한다."""
    result, _ = small_stage8_result

    assert tuple(result.condition_results) == ("uniform", "active")
    assert result.condition_results["uniform"].source_condition == (
        "link_pose_none"
    )
    assert result.condition_results["active"].source_condition == (
        "link_pose_active"
    )


def test_both_models_use_same_endpoints_and_expected_path_shapes(
    small_stage8_result: tuple[object, Path],
) -> None:
    """두 모델은 같은 직선 초기화와 9개 waypoint 문제를 공유한다."""
    result, _ = small_stage8_result

    assert result.initial_path.shape == (9, 2)
    for condition_result in result.condition_results.values():
        assert condition_result.optimized_path.shape == (9, 2)
        np.testing.assert_allclose(
            condition_result.optimized_path[0],
            result.start_configuration,
        )
        np.testing.assert_allclose(
            condition_result.optimized_path[-1],
            result.goal_configuration,
        )


def test_dense_validation_shape_uses_only_post_optimization_interpolation(
    small_stage8_result: tuple[object, Path],
) -> None:
    """9개 waypoint의 8개 구간을 3등분해 25개 GT 검증점을 만든다."""
    result, _ = small_stage8_result

    assert result.dense_initial_path.shape == (25, 2)
    assert result.initial_ground_truth_distances.shape == (25, 1)
    for condition_result in result.condition_results.values():
        assert condition_result.dense_path.shape == (25, 2)
        assert condition_result.predicted_distances.shape == (25, 1)
        assert condition_result.ground_truth_distances.shape == (25, 1)


def test_path_metrics_are_finite_and_use_ground_truth_collision_status(
    small_stage8_result: tuple[object, Path],
) -> None:
    """두 경로 모두 예측, GT, 길이, MAE와 GT 충돌 여부를 기록한다."""
    result, _ = small_stage8_result

    for condition_result in result.condition_results.values():
        metrics = condition_result.metrics
        assert math.isfinite(metrics.minimum_predicted_distance)
        assert math.isfinite(metrics.minimum_ground_truth_distance)
        assert math.isfinite(metrics.path_length)
        assert math.isfinite(metrics.path_distance_mae)
        assert math.isfinite(metrics.final_total_loss)
        assert metrics.collision_free == (
            metrics.minimum_ground_truth_distance > 0.0
        )


def test_result_files_contain_reproducibility_arrays_and_source_names(
    small_stage8_result: tuple[object, Path],
) -> None:
    """JSON, NPZ와 PNG에 두 모델의 경로 비교 결과를 저장한다."""
    _, output_directory = small_stage8_result
    assert {path.name for path in output_directory.iterdir()} == {
        "path_planning_metrics.json",
        "optimized_paths.npz",
        "path_planning_comparison.png",
    }

    with (output_directory / "path_planning_metrics.json").open(
        encoding="utf-8"
    ) as metrics_file:
        payload = json.load(metrics_file)
    assert payload["optimization_settings"]["number_of_waypoints"] == 9
    assert payload["validation_samples_per_segment"] == 3
    assert payload["conditions"]["uniform"]["source_condition"] == (
        "link_pose_none"
    )
    assert payload["conditions"]["active"]["source_condition"] == (
        "link_pose_active"
    )

    arrays = np.load(output_directory / "optimized_paths.npz")
    assert set(arrays.files) == {
        "initial_path",
        "dense_initial_path",
        "initial_ground_truth_distances",
        "uniform_optimized_path",
        "uniform_dense_path",
        "uniform_predicted_distances",
        "uniform_ground_truth_distances",
        "active_optimized_path",
        "active_dense_path",
        "active_predicted_distances",
        "active_ground_truth_distances",
    }
    assert arrays["uniform_optimized_path"].shape == (9, 2)
    assert arrays["active_ground_truth_distances"].shape == (25, 1)
    image = plt.imread(output_directory / "path_planning_comparison.png")
    assert image.ndim == 3
    assert image.shape[0] > 100
    assert image.shape[1] > 100


def test_plot_has_configuration_and_clearance_panels(
    small_stage8_result: tuple[object, Path],
) -> None:
    """비교 그림은 configuration path와 거리 곡선 두 패널이다."""
    result, _ = small_stage8_result
    figure, axes = plot_path_planning_comparison(
        result,
        link_lengths=np.asarray([1.0, 0.8]),
        obstacles=(
            STAGE8_MODULE.CircleObstacle(center=(-0.25, -1.0), radius=0.5),
            STAGE8_MODULE.CircleObstacle(center=(0.5, 1.0), radius=0.25),
        ),
        joint_limits=np.asarray([[0.0, 2.0 * np.pi]] * 2),
        safety_margin=0.08,
        grid_point_count=11,
    )
    figure.canvas.draw()

    assert axes.shape == (2,)
    assert axes[0].get_title() == "Configuration-space paths"
    assert axes[1].get_title() == "Predicted and ground-truth clearance"
    assert {line.get_label() for line in axes[0].lines} >= {
        "Initial straight path",
        "SE2NN-uniform",
        "SE2NN-active",
    }
    plt.close(figure)


def test_stage7_checkpoints_are_not_modified(
    fake_stage7_output: Path,
    tmp_path: Path,
) -> None:
    """경로 실험은 입력 체크포인트를 읽기만 하고 덮어쓰지 않는다."""
    checkpoint_paths = [
        fake_stage7_output / f"{condition_name}.pt"
        for condition_name in MODEL_CONDITIONS.values()
    ]
    checkpoint_bytes_before = [path.read_bytes() for path in checkpoint_paths]

    run_stage8_path_planning(
        stage7_output_directory=fake_stage7_output,
        output_directory=tmp_path / "second_stage8",
        optimization_settings=PathOptimizationSettings(
            number_of_waypoints=5,
            iterations=1,
        ),
        validation_samples_per_segment=1,
        grid_point_count=5,
    )

    assert [path.read_bytes() for path in checkpoint_paths] == (
        checkpoint_bytes_before
    )


def test_missing_stage7_checkpoint_is_rejected(
    fake_stage7_output: Path,
    tmp_path: Path,
) -> None:
    """비교에 필요한 active SE2NN이 없으면 명확한 오류를 반환한다."""
    (fake_stage7_output / "link_pose_active.pt").unlink()

    with pytest.raises(FileNotFoundError, match="link_pose_active.pt"):
        run_stage8_path_planning(
            stage7_output_directory=fake_stage7_output,
            output_directory=tmp_path / "missing_checkpoint_result",
            optimization_settings=PathOptimizationSettings(
                number_of_waypoints=5,
                iterations=1,
            ),
            validation_samples_per_segment=1,
            grid_point_count=5,
        )
