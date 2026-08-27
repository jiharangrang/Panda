"""Panda Stage 9 다중 실제 거리 경계 평가 테스트."""

import csv
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = (
    PROJECT_ROOT
    / "scripts"
    / "panda_7dof"
    / "evaluate_stage9_threshold_sweep.py"
)
MODULE_NAME = "evaluate_panda_stage9_threshold_sweep"
MODULE_SPEC = importlib.util.spec_from_file_location(MODULE_NAME, SCRIPT_PATH)
if MODULE_SPEC is None or MODULE_SPEC.loader is None:
    raise RuntimeError(f"failed to load threshold sweep: {SCRIPT_PATH}")
SWEEP_MODULE = importlib.util.module_from_spec(MODULE_SPEC)
sys.modules[MODULE_NAME] = SWEEP_MODULE
MODULE_SPEC.loader.exec_module(SWEEP_MODULE)

CONDITION_KEYS = SWEEP_MODULE.CONDITION_KEYS
DEFAULT_THRESHOLDS = SWEEP_MODULE.DEFAULT_THRESHOLDS
evaluate_threshold_sweep = SWEEP_MODULE.evaluate_threshold_sweep
save_threshold_sweep_artifacts = SWEEP_MODULE.save_threshold_sweep_artifacts


def _sha256(path: Path) -> str:
    """fixture artifact SHA-256을 계산한다."""
    with path.open("rb") as input_file:
        return hashlib.file_digest(input_file, "sha256").hexdigest()


def _write_inputs(tmp_path: Path) -> tuple[Path, dict[str, Path]]:
    """모든 경계에 양 class가 존재하는 공통 test와 네 prediction을 만든다."""
    true_distances = np.asarray(
        [
            -0.004,
            -0.003,
            0.002,
            0.004,
            -0.008,
            -0.006,
            0.007,
            0.009,
            -0.015,
            -0.012,
            0.011,
            0.017,
            -0.040,
            -0.030,
            0.025,
            0.045,
            -0.080,
            -0.060,
            0.055,
            0.090,
        ],
        dtype=np.float32,
    ).reshape(-1, 1)
    test_path = tmp_path / "uniform_dataset.npz"
    np.savez_compressed(
        test_path,
        joint_angles=np.zeros((true_distances.size, 7), dtype=np.float32),
        distances=true_distances,
    )
    test_sha256 = _sha256(test_path)

    evaluation_directories = {}
    offsets = {
        "joint_none": 0.003,
        "joint_active": 0.002,
        "se3_none": 0.001,
        "se3_active": 0.0005,
    }
    alternating_sign = np.where(
        np.arange(true_distances.size) % 2 == 0,
        1.0,
        -1.0,
    ).reshape(-1, 1)
    for key in CONDITION_KEYS:
        directory = tmp_path / key
        directory.mkdir()
        predictions = true_distances + offsets[key] * alternating_sign
        prediction_path = directory / "predictions.npz"
        np.savez_compressed(
            prediction_path,
            predicted_distances=predictions.astype(np.float32),
        )
        model_name = "JointNN" if key.startswith("joint_") else "SE3NN"
        summary = {
            "model": {"name": model_name},
            "test_dataset": {
                "path": str(test_path),
                "sha256": test_sha256,
                "sample_count": true_distances.size,
            },
            "predictions": {
                "path": str(prediction_path),
                "sha256": _sha256(prediction_path),
                "shape": [true_distances.size, 1],
                "dtype": "float32",
            },
        }
        (directory / "evaluation_summary.json").write_text(
            json.dumps(summary),
            encoding="utf-8",
        )
        evaluation_directories[key] = directory
    return test_path, evaluation_directories


def test_evaluates_four_conditions_at_five_thresholds(tmp_path: Path) -> None:
    """동일 test에서 네 조건과 기본 다섯 경계를 모두 계산한다."""
    test_path, evaluation_directories = _write_inputs(tmp_path)

    result = evaluate_threshold_sweep(
        test_dataset_path=test_path,
        evaluation_directories=evaluation_directories,
    )

    assert result.thresholds_m == DEFAULT_THRESHOLDS
    assert result.sample_count == 20
    assert result.collision_sample_count == 10
    assert tuple(condition.key for condition in result.conditions) == CONDITION_KEYS
    assert all(len(condition.thresholds) == 5 for condition in result.conditions)
    for condition in result.conditions:
        counts = [item.near_sample_count for item in condition.thresholds]
        assert counts == sorted(counts)
        assert counts == [4, 8, 12, 16, 20]
        assert all(0.0 <= item.near_accuracy <= 1.0 for item in condition.thresholds)
        assert all(0.0 <= item.near_auroc <= 1.0 for item in condition.thresholds)


def test_saves_json_and_long_form_csv_with_provenance(tmp_path: Path) -> None:
    """JSON은 hash 계약을, CSV는 조건-경계별 한 행을 보존한다."""
    test_path, evaluation_directories = _write_inputs(tmp_path)
    result = evaluate_threshold_sweep(
        test_dataset_path=test_path,
        evaluation_directories=evaluation_directories,
    )

    artifacts = save_threshold_sweep_artifacts(
        result,
        output_directory=tmp_path / "result",
    )

    payload = json.loads(artifacts.summary_path.read_text(encoding="utf-8"))
    assert payload["protocol"]["test_dataset_sha256"] == _sha256(test_path)
    assert payload["protocol"]["thresholds_m"] == list(DEFAULT_THRESHOLDS)
    assert set(payload["conditions"]) == set(CONDITION_KEYS)
    with artifacts.csv_path.open(encoding="utf-8", newline="") as csv_file:
        rows = list(csv.DictReader(csv_file))
    assert len(rows) == 20
    assert rows[0]["condition"] == "joint_none"
    assert float(rows[0]["threshold_m"]) == pytest.approx(0.005)
    assert rows[-1]["condition"] == "se3_active"
    assert float(rows[-1]["threshold_m"]) == pytest.approx(0.1)


def test_rejects_mixed_test_dataset_hash(tmp_path: Path) -> None:
    """다른 test dataset에서 나온 prediction을 같은 sweep에 섞지 않는다."""
    test_path, evaluation_directories = _write_inputs(tmp_path)
    summary_path = (
        evaluation_directories["se3_active"] / "evaluation_summary.json"
    )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["test_dataset"]["sha256"] = "0" * 64
    summary_path.write_text(json.dumps(summary), encoding="utf-8")

    with pytest.raises(ValueError, match="test dataset SHA-256 does not match"):
        evaluate_threshold_sweep(
            test_dataset_path=test_path,
            evaluation_directories=evaluation_directories,
        )


def test_rejects_prediction_changed_after_evaluation(tmp_path: Path) -> None:
    """평가 summary 이후 바뀐 prediction artifact를 거부한다."""
    test_path, evaluation_directories = _write_inputs(tmp_path)
    prediction_path = evaluation_directories["joint_active"] / "predictions.npz"
    np.savez_compressed(
        prediction_path,
        predicted_distances=np.zeros((20, 1), dtype=np.float32),
    )

    with pytest.raises(ValueError, match="prediction SHA-256 does not match"):
        evaluate_threshold_sweep(
            test_dataset_path=test_path,
            evaluation_directories=evaluation_directories,
        )


@pytest.mark.parametrize(
    "thresholds",
    [(), (0.01, 0.01), (0.02, 0.01), (0.0,), (float("inf"),)],
)
def test_rejects_invalid_threshold_contract(
    tmp_path: Path,
    thresholds: tuple[float, ...],
) -> None:
    """비어 있거나 비양수·비유한·중복·역순 경계를 거부한다."""
    test_path, evaluation_directories = _write_inputs(tmp_path)

    with pytest.raises(ValueError, match="thresholds"):
        evaluate_threshold_sweep(
            test_dataset_path=test_path,
            evaluation_directories=evaluation_directories,
            thresholds=thresholds,
        )


def test_refuses_to_overwrite_existing_results(tmp_path: Path) -> None:
    """명시적 overwrite 없이 기존 분석 결과를 덮어쓰지 않는다."""
    test_path, evaluation_directories = _write_inputs(tmp_path)
    result = evaluate_threshold_sweep(
        test_dataset_path=test_path,
        evaluation_directories=evaluation_directories,
    )
    output_directory = tmp_path / "result"
    save_threshold_sweep_artifacts(
        result,
        output_directory=output_directory,
    )

    with pytest.raises(FileExistsError, match="--overwrite"):
        save_threshold_sweep_artifacts(
            result,
            output_directory=output_directory,
        )
