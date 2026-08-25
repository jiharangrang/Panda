"""JointNN과 SE2NN uniform 비교 실험의 작은 end-to-end 테스트."""

import json
import importlib.util
import math
from pathlib import Path
import sys

import numpy as np
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = PROJECT_ROOT / "scripts" / "planar_2r" / "compare_joint_se2_nn.py"
MODULE_NAME = "compare_joint_se2_nn"
MODULE_SPEC = importlib.util.spec_from_file_location(MODULE_NAME, SCRIPT_PATH)
if MODULE_SPEC is None or MODULE_SPEC.loader is None:
    raise RuntimeError(f"failed to load comparison script: {SCRIPT_PATH}")
COMPARISON_MODULE = importlib.util.module_from_spec(MODULE_SPEC)
sys.modules[MODULE_NAME] = COMPARISON_MODULE
MODULE_SPEC.loader.exec_module(COMPARISON_MODULE)

ComparisonSettings = COMPARISON_MODULE.ComparisonSettings
RepresentationComparisonResult = COMPARISON_MODULE.RepresentationComparisonResult
run_representation_comparison = (
    COMPARISON_MODULE.run_representation_comparison
)


def test_default_near_boundary_distance_uses_paper_range() -> None:
    """기본 near 영역은 논문 기준인 거리 절댓값 0.1 이하이다."""
    assert ComparisonSettings().near_boundary_distance == pytest.approx(0.1)


@pytest.fixture()
def small_settings() -> ComparisonSettings:
    """단위 테스트에서 빠르게 실행되는 비교 설정."""
    return ComparisonSettings(
        number_of_training_samples=24,
        number_of_validation_samples=20,
        number_of_test_samples=18,
        epochs=2,
        batch_size=8,
        learning_rate=1e-3,
        grid_point_count=9,
        inference_batch_size=16,
        near_boundary_distance=10.0,
        hidden_dimensions=(8,),
    )


@pytest.fixture()
def comparison_result(
    tmp_path: Path,
    small_settings: ComparisonSettings,
) -> tuple[RepresentationComparisonResult, Path]:
    """작은 CPU 비교 실험을 한 번 실행해 여러 테스트가 공유한다."""
    output_directory = tmp_path / "comparison"
    result = run_representation_comparison(
        settings=small_settings,
        output_directory=output_directory,
        device="cpu",
    )

    return result, output_directory


def test_both_models_share_dataset_shapes_and_prediction_targets(
    comparison_result: tuple[RepresentationComparisonResult, Path],
) -> None:
    """두 모델은 같은 관절각과 정답 거리 행렬에 대해 평가된다."""
    result, _ = comparison_result

    assert result.training_joint_angles.shape == (24, 2)
    assert result.training_distances.shape == (24, 1)
    assert result.validation_joint_angles.shape == (20, 2)
    assert result.validation_distances.shape == (20, 1)
    assert result.test_joint_angles.shape == (18, 2)
    assert result.test_distances.shape == (18, 1)
    assert result.joint_nn.test_predictions.shape == result.test_distances.shape
    assert result.se2_nn.test_predictions.shape == result.test_distances.shape


def test_metrics_are_finite_and_record_model_parameter_counts(
    comparison_result: tuple[RepresentationComparisonResult, Path],
) -> None:
    """두 모델의 독립 test 지표와 파라미터 수가 기록된다."""
    result, _ = comparison_result

    for model_result in (result.joint_nn, result.se2_nn):
        metrics = model_result.metrics
        assert math.isfinite(metrics.best_validation_mse)
        assert math.isfinite(metrics.test_mse)
        assert 0.0 <= metrics.test_collision_accuracy <= 1.0
        assert 0.0 <= metrics.test_collision_auroc <= 1.0
        assert 0.0 <= metrics.near_boundary_test_accuracy <= 1.0
        assert 0.0 <= metrics.near_boundary_test_auroc <= 1.0
        assert 0.0 <= metrics.grid_collision_accuracy <= 1.0
        assert metrics.near_boundary_test_sample_count == 18
        assert metrics.parameter_count > 0

    assert (
        result.se2_nn.metrics.parameter_count
        > result.joint_nn.metrics.parameter_count
    )


def test_comparison_saves_all_reproducibility_artifacts(
    comparison_result: tuple[RepresentationComparisonResult, Path],
) -> None:
    """데이터, 모델, 예측, 학습 기록과 지표 파일이 모두 저장된다."""
    _, output_directory = comparison_result
    expected_filenames = {
        "training_dataset.npz",
        "validation_dataset.npz",
        "test_dataset.npz",
        "joint_nn.pt",
        "se2_nn.pt",
        "comparison_metrics.json",
        "training_histories.npz",
        "test_predictions.npz",
        "grid_predictions.npz",
    }

    assert {path.name for path in output_directory.iterdir()} == expected_filenames

    with (output_directory / "comparison_metrics.json").open(
        encoding="utf-8"
    ) as metrics_file:
        metrics_payload = json.load(metrics_file)

    assert metrics_payload["settings"]["test_random_seed"] == 2
    assert metrics_payload["joint_nn"]["parameter_count"] > 0
    assert 0.0 <= metrics_payload["joint_nn"]["test_collision_auroc"] <= 1.0
    assert (
        0.0
        <= metrics_payload["joint_nn"]["near_boundary_test_auroc"]
        <= 1.0
    )
    assert metrics_payload["se2_nn"]["parameter_count"] > 0
    assert 0.0 <= metrics_payload["se2_nn"]["test_collision_auroc"] <= 1.0
    assert (
        0.0
        <= metrics_payload["se2_nn"]["near_boundary_test_auroc"]
        <= 1.0
    )


def test_fixed_seeds_reproduce_data_predictions_and_metrics(
    comparison_result: tuple[RepresentationComparisonResult, Path],
    tmp_path: Path,
    small_settings: ComparisonSettings,
) -> None:
    """같은 seed로 다시 실행하면 데이터와 수치 결과가 동일하다."""
    first_result, _ = comparison_result
    second_result = run_representation_comparison(
        settings=small_settings,
        output_directory=tmp_path / "comparison_repeat",
        device="cpu",
    )

    np.testing.assert_array_equal(
        first_result.test_joint_angles,
        second_result.test_joint_angles,
    )
    np.testing.assert_allclose(
        first_result.joint_nn.test_predictions,
        second_result.joint_nn.test_predictions,
        atol=0.0,
        rtol=0.0,
    )
    np.testing.assert_allclose(
        first_result.se2_nn.test_predictions,
        second_result.se2_nn.test_predictions,
        atol=0.0,
        rtol=0.0,
    )
    assert first_result.joint_nn.metrics == second_result.joint_nn.metrics
    assert first_result.se2_nn.metrics == second_result.se2_nn.metrics
