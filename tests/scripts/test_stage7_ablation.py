"""논문식 2x2 Stage 7 ablation의 작은 end-to-end 테스트."""

import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest

from snu_alcd.experiments import AblationProtocol, TrainingProcedure


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = PROJECT_ROOT / "scripts" / "planar_2r" / "run_stage7_ablation.py"
MODULE_NAME = "run_stage7_ablation"
MODULE_SPEC = importlib.util.spec_from_file_location(MODULE_NAME, SCRIPT_PATH)
if MODULE_SPEC is None or MODULE_SPEC.loader is None:
    raise RuntimeError(f"failed to load Stage 7 script: {SCRIPT_PATH}")
ABLATION_MODULE = importlib.util.module_from_spec(MODULE_SPEC)
sys.modules[MODULE_NAME] = ABLATION_MODULE
MODULE_SPEC.loader.exec_module(ABLATION_MODULE)

Stage7AblationResult = ABLATION_MODULE.Stage7AblationResult
run_stage7_ablation = ABLATION_MODULE.run_stage7_ablation


@pytest.fixture()
def small_protocol() -> AblationProtocol:
    """네 조건을 빠르게 검증하는 작은 학습 설정."""
    return AblationProtocol(
        number_of_training_samples=24,
        number_of_validation_samples=20,
        number_of_test_samples=18,
        initial_epochs=2,
        number_of_active_iterations=2,
        number_of_replaced_samples=4,
        epochs_per_active_iteration=1,
        batch_size=8,
        learning_rate=1e-3,
        near_boundary_distance=10.0,
        hidden_dimensions=(8,),
        mcmc_steps=2,
    )


@pytest.fixture()
def ablation_result(
    tmp_path: Path,
    small_protocol: AblationProtocol,
) -> tuple[Stage7AblationResult, Path]:
    """CPU에서 작은 네 조건 실험을 한 번 실행해 공유한다."""
    output_directory = tmp_path / "stage7"
    result = run_stage7_ablation(
        protocol=small_protocol,
        output_directory=output_directory,
        device="cpu",
        verbose=False,
    )

    return result, output_directory


def test_all_conditions_share_data_with_expected_shapes(
    ablation_result: tuple[Stage7AblationResult, Path],
) -> None:
    """네 조건이 하나의 초기, validation, test 행렬을 공유한다."""
    result, _ = ablation_result

    assert result.initial_training_joint_angles.shape == (24, 2)
    assert result.initial_training_distances.shape == (24, 1)
    assert result.validation_joint_angles.shape == (20, 2)
    assert result.validation_distances.shape == (20, 1)
    assert result.test_joint_angles.shape == (18, 2)
    assert result.test_distances.shape == (18, 1)
    assert tuple(result.condition_results) == (
        "joint_none",
        "joint_active",
        "link_pose_none",
        "link_pose_active",
    )


def test_none_keeps_initial_data_while_active_replaces_samples(
    ablation_result: tuple[Stage7AblationResult, Path],
) -> None:
    """none은 D0를 유지하고 active만 자체 복사본을 갱신한다."""
    result, _ = ablation_result

    for name in ("joint_none", "link_pose_none"):
        condition_result = result.condition_results[name]
        np.testing.assert_array_equal(
            condition_result.final_training_joint_angles,
            result.initial_training_joint_angles,
        )
        np.testing.assert_array_equal(
            condition_result.final_training_distances,
            result.initial_training_distances,
        )

    for name in ("joint_active", "link_pose_active"):
        condition_result = result.condition_results[name]
        assert condition_result.final_training_joint_angles.shape == (24, 2)
        assert condition_result.final_training_distances.shape == (24, 1)
        assert not np.array_equal(
            condition_result.final_training_joint_angles,
            result.initial_training_joint_angles,
        )


def test_all_conditions_use_equal_epoch_budget_and_expected_label_budget(
    ablation_result: tuple[Stage7AblationResult, Path],
    small_protocol: AblationProtocol,
) -> None:
    """네 조건의 epoch는 같고 GT label 수만 절차에 따라 다르다."""
    result, _ = ablation_result

    for condition_result in result.condition_results.values():
        metrics = condition_result.metrics
        assert metrics.total_training_epochs == small_protocol.total_training_epochs
        expected_label_count = small_protocol.ground_truth_label_count(
            condition_result.condition.training_procedure
        )
        assert metrics.ground_truth_label_count == expected_label_count

    assert (
        result.condition_results["joint_none"].metrics.ground_truth_label_count
        == 24
    )
    assert (
        result.condition_results["joint_active"].metrics.ground_truth_label_count
        == 32
    )


def test_all_conditions_record_finite_common_test_metrics(
    ablation_result: tuple[Stage7AblationResult, Path],
) -> None:
    """네 조건을 같은 test split과 논문식 지표로 평가한다."""
    result, _ = ablation_result

    for condition_result in result.condition_results.values():
        metrics = condition_result.metrics
        assert math.isfinite(metrics.validation_mse)
        assert math.isfinite(metrics.test_mse)
        assert 0.0 <= metrics.test_collision_accuracy <= 1.0
        assert 0.0 <= metrics.test_collision_auroc <= 1.0
        assert 0.0 <= metrics.near_boundary_test_accuracy <= 1.0
        assert 0.0 <= metrics.near_boundary_test_auroc <= 1.0
        assert metrics.near_boundary_test_sample_count == 18
        assert 0.0 <= metrics.final_training_near_boundary_ratio <= 1.0
        assert metrics.parameter_count > 0
        assert condition_result.test_predictions.shape == (18, 1)


def test_saved_artifacts_contain_all_conditions_and_protocol(
    ablation_result: tuple[Stage7AblationResult, Path],
) -> None:
    """공유 데이터, 네 모델, 예측, 기록과 지표를 저장한다."""
    _, output_directory = ablation_result
    expected_filenames = {
        "initial_training_dataset.npz",
        "validation_dataset.npz",
        "test_dataset.npz",
        "test_predictions.npz",
        "final_training_datasets.npz",
        "training_histories.npz",
        "ablation_metrics.json",
        "joint_none.pt",
        "joint_active.pt",
        "link_pose_none.pt",
        "link_pose_active.pt",
    }

    assert {path.name for path in output_directory.iterdir()} == expected_filenames

    with (output_directory / "ablation_metrics.json").open(
        encoding="utf-8"
    ) as metrics_file:
        payload = json.load(metrics_file)

    assert payload["protocol"]["initial_epochs"] == 2
    assert tuple(payload["conditions"]) == (
        "joint_none",
        "joint_active",
        "link_pose_none",
        "link_pose_active",
    )
    assert (
        payload["conditions"]["joint_none"]["training_procedure"]
        == TrainingProcedure.NONE.value
    )
    assert (
        payload["conditions"]["joint_active"]["training_procedure"]
        == TrainingProcedure.ACTIVE.value
    )

    predictions = np.load(output_directory / "test_predictions.npz")
    assert set(predictions.files) == {
        "ground_truth",
        "joint_none",
        "joint_active",
        "link_pose_none",
        "link_pose_active",
    }


def test_fixed_seeds_reproduce_predictions_and_metrics(
    ablation_result: tuple[Stage7AblationResult, Path],
    tmp_path: Path,
    small_protocol: AblationProtocol,
) -> None:
    """동일 protocol로 재실행하면 네 조건의 결과가 동일하다."""
    first_result, _ = ablation_result
    second_result = run_stage7_ablation(
        protocol=small_protocol,
        output_directory=tmp_path / "stage7_repeat",
        device="cpu",
        verbose=False,
    )

    for name in first_result.condition_results:
        first_condition = first_result.condition_results[name]
        second_condition = second_result.condition_results[name]
        np.testing.assert_array_equal(
            first_condition.final_training_joint_angles,
            second_condition.final_training_joint_angles,
        )
        np.testing.assert_allclose(
            first_condition.test_predictions,
            second_condition.test_predictions,
            atol=0.0,
            rtol=0.0,
        )
        assert first_condition.metrics == second_condition.metrics
