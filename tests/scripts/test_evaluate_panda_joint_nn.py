"""Panda JointNN 고정 test dataset 평가 실행기 테스트."""

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from snu_alcd.models.joint_nn import JointNN

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = PROJECT_ROOT / "scripts" / "panda_7dof" / "evaluate_joint_nn.py"
MODULE_NAME = "evaluate_panda_joint_nn"
MODULE_SPEC = importlib.util.spec_from_file_location(MODULE_NAME, SCRIPT_PATH)
if MODULE_SPEC is None or MODULE_SPEC.loader is None:
    raise RuntimeError(f"failed to load Panda evaluation script: {SCRIPT_PATH}")
EVALUATION_MODULE = importlib.util.module_from_spec(MODULE_SPEC)
sys.modules[MODULE_NAME] = EVALUATION_MODULE
MODULE_SPEC.loader.exec_module(EVALUATION_MODULE)

PandaJointNNEvaluationSettings = (
    EVALUATION_MODULE.PandaJointNNEvaluationSettings
)
run_panda_joint_nn_evaluation = EVALUATION_MODULE.run_panda_joint_nn_evaluation
select_evaluation_device = EVALUATION_MODULE.select_evaluation_device


def _write_checkpoint(path: Path, *, input_dimension: int = 7) -> Path:
    """평가 smoke test용 일반 JointNN checkpoint를 저장한다."""
    torch.manual_seed(13)
    model = JointNN(
        input_dimension=input_dimension,
        hidden_dimensions=(16, 16),
    )
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_dimension": input_dimension,
            "hidden_dimensions": (16, 16),
        },
        path,
    )
    return path


def _write_test_dataset(path: Path, *, sample_count: int = 32) -> Path:
    """충돌·비충돌과 near 두 class를 모두 가진 test NPZ를 저장한다."""
    random_generator = np.random.default_rng(31)
    joint_angles = random_generator.uniform(
        -1.0,
        1.0,
        size=(sample_count, 7),
    )
    distances = np.linspace(-0.08, 0.08, sample_count).reshape(-1, 1)
    np.savez_compressed(
        path,
        joint_angles=joint_angles,
        distances=distances,
    )
    return path


@pytest.fixture()
def small_evaluation_run(tmp_path: Path) -> tuple[object, Path, Path, Path]:
    """여러 저장 검증이 공유할 작은 CPU 평가를 실행한다."""
    checkpoint_path = _write_checkpoint(tmp_path / "joint_nn.pt")
    dataset_path = _write_test_dataset(tmp_path / "test_dataset.npz")
    output_directory = tmp_path / "evaluation"
    result = run_panda_joint_nn_evaluation(
        checkpoint_path=checkpoint_path,
        test_dataset_path=dataset_path,
        output_directory=output_directory,
        settings=PandaJointNNEvaluationSettings(
            batch_size=7,
            near_boundary_distance=0.1,
            requested_device="cpu",
        ),
    )
    return result, checkpoint_path, dataset_path, output_directory


def test_default_settings_match_panda_test_protocol() -> None:
    """기본 평가 batch와 paper near 폭을 고정한다."""
    settings = PandaJointNNEvaluationSettings()

    assert settings.batch_size == 100_000
    assert settings.near_boundary_distance == pytest.approx(0.1)
    assert settings.requested_device == "auto"


def test_evaluation_saves_summary_and_predictions(
    small_evaluation_run: tuple[object, Path, Path, Path],
) -> None:
    """평가가 JSON과 test 행 순서의 예측 NPZ를 저장한다."""
    result, _, _, output_directory = small_evaluation_run

    assert {path.name for path in output_directory.iterdir()} == {
        "evaluation_summary.json",
        "predictions.npz",
    }
    with np.load(result.predictions_path, allow_pickle=False) as predictions:
        assert predictions.files == ["predicted_distances"]
        assert predictions["predicted_distances"].shape == (32, 1)
        assert predictions["predicted_distances"].dtype == np.float32
        assert np.all(np.isfinite(predictions["predicted_distances"]))


def test_summary_records_provenance_metrics_and_cpu_execution(
    small_evaluation_run: tuple[object, Path, Path, Path],
) -> None:
    """요약이 입력 hash, metric, 모델과 실제 실행 장치를 기록한다."""
    result, checkpoint_path, dataset_path, _ = small_evaluation_run
    with result.summary_path.open(encoding="utf-8") as summary_file:
        summary = json.load(summary_file)

    assert summary["checkpoint"]["path"] == str(checkpoint_path.resolve())
    assert len(summary["checkpoint"]["sha256"]) == 64
    assert summary["test_dataset"]["path"] == str(dataset_path.resolve())
    assert len(summary["test_dataset"]["sha256"]) == 64
    assert summary["test_dataset"]["sample_count"] == 32
    assert summary["test_dataset"]["joint_angles_shape"] == [32, 7]
    assert summary["test_dataset"]["distances_shape"] == [32, 1]
    assert summary["model"] == {
        "name": "JointNN",
        "input_dimension": 7,
        "hidden_dimensions": [16, 16],
        "parameter_count": 417,
    }
    regression = summary["regression_metrics"]
    classification = summary["classification_metrics"]
    assert regression["sample_count"] == 32
    assert regression["near_sample_count"] == 32
    assert math.isfinite(regression["mse"])
    assert math.isfinite(regression["near_mse"])
    assert classification["sample_count"] == 32
    assert classification["near_sample_count"] == 32
    assert math.isfinite(classification["accuracy"])
    assert math.isfinite(classification["auroc"])
    assert summary["execution"]["selected_device"] == "cpu"
    assert summary["execution"]["device_name"] == "CPU"
    assert summary["execution"]["inference_seconds"] >= 0.0
    assert summary["predictions"]["shape"] == [32, 1]
    assert summary["predictions"]["dtype"] == "float32"
    assert len(summary["predictions"]["sha256"]) == 64


def test_existing_evaluation_is_not_overwritten_by_default(
    small_evaluation_run: tuple[object, Path, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """기존 결과가 있으면 checkpoint나 test NPZ를 다시 읽지 않는다."""
    _, checkpoint_path, dataset_path, output_directory = small_evaluation_run

    def fail_if_loaded(*args: object, **kwargs: object) -> object:
        raise AssertionError(f"unexpected load: {args}, {kwargs}")

    monkeypatch.setattr(
        EVALUATION_MODULE,
        "_load_model_checkpoint",
        fail_if_loaded,
    )
    with pytest.raises(FileExistsError, match="without --overwrite"):
        run_panda_joint_nn_evaluation(
            checkpoint_path=checkpoint_path,
            test_dataset_path=dataset_path,
            output_directory=output_directory,
            settings=PandaJointNNEvaluationSettings(requested_device="cpu"),
        )


def test_checkpoint_input_dimension_must_be_seven(tmp_path: Path) -> None:
    """Panda JointNN 평가에는 7차원 checkpoint만 허용한다."""
    checkpoint_path = _write_checkpoint(
        tmp_path / "invalid_joint_nn.pt",
        input_dimension=6,
    )
    dataset_path = _write_test_dataset(tmp_path / "test_dataset.npz")

    with pytest.raises(ValueError, match="input_dimension must be 7"):
        run_panda_joint_nn_evaluation(
            checkpoint_path=checkpoint_path,
            test_dataset_path=dataset_path,
            output_directory=tmp_path / "evaluation",
            settings=PandaJointNNEvaluationSettings(requested_device="cpu"),
        )


@pytest.mark.parametrize(
    ("arrays", "message"),
    [
        ({"joint_angles": np.zeros((4, 7))}, "missing required arrays"),
        (
            {
                "joint_angles": np.zeros((4, 6)),
                "distances": np.zeros((4, 1)),
            },
            "joint_angles must have shape",
        ),
        (
            {
                "joint_angles": np.zeros((4, 7)),
                "distances": np.zeros((4,)),
            },
            "distances must have shape",
        ),
    ],
)
def test_invalid_test_npz_is_rejected(
    tmp_path: Path,
    arrays: dict[str, np.ndarray],
    message: str,
) -> None:
    """필수 배열이 없거나 Panda test 형태가 아니면 거부한다."""
    checkpoint_path = _write_checkpoint(tmp_path / "joint_nn.pt")
    dataset_path = tmp_path / "invalid_test_dataset.npz"
    np.savez_compressed(dataset_path, **arrays)

    with pytest.raises(ValueError, match=message):
        run_panda_joint_nn_evaluation(
            checkpoint_path=checkpoint_path,
            test_dataset_path=dataset_path,
            output_directory=tmp_path / "evaluation",
            settings=PandaJointNNEvaluationSettings(requested_device="cpu"),
        )


def test_explicit_cpu_device_is_always_available() -> None:
    """GPU 없는 로컬에서도 명시적 CPU 평가를 실행할 수 있다."""
    assert select_evaluation_device("cpu") == torch.device("cpu")


@pytest.mark.parametrize(
    ("keyword_arguments", "error_type", "message"),
    [
        ({"batch_size": 0}, ValueError, "batch_size must be positive"),
        (
            {"near_boundary_distance": float("inf")},
            ValueError,
            "near_boundary_distance must be a positive finite value",
        ),
        (
            {"requested_device": "tpu"},
            ValueError,
            "requested_device must be one of",
        ),
    ],
)
def test_invalid_evaluation_settings_are_rejected(
    keyword_arguments: dict[str, object],
    error_type: type[Exception],
    message: str,
) -> None:
    """잘못된 batch, near 폭과 장치 요청을 실행 전에 거부한다."""
    with pytest.raises(error_type, match=message):
        PandaJointNNEvaluationSettings(**keyword_arguments)
