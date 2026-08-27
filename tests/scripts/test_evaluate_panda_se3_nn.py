"""Panda SE3NN 고정 test dataset 평가 실행기 테스트."""

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from snu_alcd.models.se3_nn import SE3NN

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = PROJECT_ROOT / "scripts" / "panda_7dof" / "evaluate_joint_nn.py"
MODULE_NAME = "evaluate_panda_se3_nn"
MODULE_SPEC = importlib.util.spec_from_file_location(MODULE_NAME, SCRIPT_PATH)
if MODULE_SPEC is None or MODULE_SPEC.loader is None:
    raise RuntimeError(f"failed to load Panda evaluation script: {SCRIPT_PATH}")
EVALUATION_MODULE = importlib.util.module_from_spec(MODULE_SPEC)
sys.modules[MODULE_NAME] = EVALUATION_MODULE
MODULE_SPEC.loader.exec_module(EVALUATION_MODULE)

PandaJointNNEvaluationSettings = EVALUATION_MODULE.PandaJointNNEvaluationSettings
run_panda_se3_nn_evaluation = EVALUATION_MODULE.run_panda_se3_nn_evaluation


def _write_se3_checkpoint(
    path: Path,
    *,
    feature_dimension: int = 84,
    model_name: str = "SE3NN",
) -> Path:
    """평가 smoke test용 SE3NN checkpoint를 저장한다."""
    torch.manual_seed(17)
    model = SE3NN(hidden_dimensions=(16, 16))
    torch.save(
        {
            "model_name": model_name,
            "model_state_dict": model.state_dict(),
            "joint_input_dimension": 7,
            "feature_dimension": feature_dimension,
            "hidden_dimensions": (16, 16),
        },
        path,
    )
    return path


def _write_test_dataset(path: Path, *, sample_count: int = 32) -> Path:
    """충돌·비충돌 class가 모두 포함된 작은 Panda test NPZ를 저장한다."""
    random_generator = np.random.default_rng(41)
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
def small_se3_evaluation_run(tmp_path: Path) -> tuple[object, Path, Path, Path]:
    """여러 검증이 공유할 작은 CPU SE3NN 평가를 실행한다."""
    checkpoint_path = _write_se3_checkpoint(tmp_path / "se3_nn.pt")
    dataset_path = _write_test_dataset(tmp_path / "test_dataset.npz")
    output_directory = tmp_path / "evaluation"
    result = run_panda_se3_nn_evaluation(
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


def test_se3_evaluation_saves_predictions_in_test_order(
    small_se3_evaluation_run: tuple[object, Path, Path, Path],
) -> None:
    """SE3NN 평가도 공통 JSON과 행 순서가 보존된 예측 NPZ를 만든다."""
    result, _, _, output_directory = small_se3_evaluation_run

    assert {path.name for path in output_directory.iterdir()} == {
        "evaluation_summary.json",
        "predictions.npz",
    }
    with np.load(result.predictions_path, allow_pickle=False) as predictions:
        assert predictions.files == ["predicted_distances"]
        assert predictions["predicted_distances"].shape == (32, 1)
        assert predictions["predicted_distances"].dtype == np.float32
        assert np.all(np.isfinite(predictions["predicted_distances"]))


def test_se3_summary_records_representation_and_common_metrics(
    small_se3_evaluation_run: tuple[object, Path, Path, Path],
) -> None:
    """summary가 SE(3) 차원과 JointNN과 같은 test metric을 기록한다."""
    result, checkpoint_path, dataset_path, _ = small_se3_evaluation_run
    with result.summary_path.open(encoding="utf-8") as summary_file:
        summary = json.load(summary_file)

    assert summary["checkpoint"]["path"] == str(checkpoint_path.resolve())
    assert len(summary["checkpoint"]["sha256"]) == 64
    assert summary["test_dataset"]["path"] == str(dataset_path.resolve())
    assert summary["test_dataset"]["sample_count"] == 32
    assert summary["model"] == {
        "name": "SE3NN",
        "joint_input_dimension": 7,
        "feature_dimension": 84,
        "hidden_dimensions": [16, 16],
        "parameter_count": 1_649,
    }
    assert math.isfinite(summary["regression_metrics"]["mse"])
    assert math.isfinite(summary["regression_metrics"]["near_mse"])
    assert math.isfinite(summary["classification_metrics"]["accuracy"])
    assert math.isfinite(summary["classification_metrics"]["auroc"])
    assert summary["execution"]["selected_device"] == "cpu"
    assert summary["predictions"]["shape"] == [32, 1]


@pytest.mark.parametrize(
    ("checkpoint_overrides", "message"),
    [
        ({"feature_dimension": 83}, "feature_dimension must be 84"),
        ({"model_name": "JointNN"}, "model_name must be SE3NN"),
    ],
)
def test_se3_checkpoint_metadata_must_match_model(
    tmp_path: Path,
    checkpoint_overrides: dict[str, object],
    message: str,
) -> None:
    """다른 표현 또는 모델 checkpoint를 SE3NN으로 잘못 읽지 않는다."""
    checkpoint_path = _write_se3_checkpoint(
        tmp_path / "invalid.pt",
        feature_dimension=int(checkpoint_overrides.get("feature_dimension", 84)),
        model_name=str(checkpoint_overrides.get("model_name", "SE3NN")),
    )
    dataset_path = _write_test_dataset(tmp_path / "test_dataset.npz")

    with pytest.raises(ValueError, match=message):
        run_panda_se3_nn_evaluation(
            checkpoint_path=checkpoint_path,
            test_dataset_path=dataset_path,
            output_directory=tmp_path / "evaluation",
            settings=PandaJointNNEvaluationSettings(requested_device="cpu"),
        )


def test_existing_se3_evaluation_is_not_overwritten_by_default(
    small_se3_evaluation_run: tuple[object, Path, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """기존 결과가 있으면 SE3NN checkpoint를 다시 읽지 않는다."""
    _, checkpoint_path, dataset_path, output_directory = small_se3_evaluation_run

    def fail_if_loaded(*args: object, **kwargs: object) -> object:
        raise AssertionError(f"unexpected load: {args}, {kwargs}")

    monkeypatch.setattr(
        EVALUATION_MODULE,
        "_load_se3_model_checkpoint",
        fail_if_loaded,
    )
    with pytest.raises(FileExistsError, match="without --overwrite"):
        run_panda_se3_nn_evaluation(
            checkpoint_path=checkpoint_path,
            test_dataset_path=dataset_path,
            output_directory=output_directory,
            settings=PandaJointNNEvaluationSettings(requested_device="cpu"),
        )


def test_cli_keeps_joint_default_and_selects_se3_explicitly() -> None:
    """기존 평가는 JointNN이고 명시한 경우에만 SE3NN을 선택한다."""
    parser = EVALUATION_MODULE._build_argument_parser()

    joint_arguments = parser.parse_args([])
    se3_arguments = parser.parse_args(["--model", "se3"])

    assert joint_arguments.model == "joint"
    assert se3_arguments.model == "se3"
    assert joint_arguments.checkpoint is None
    assert se3_arguments.checkpoint is None
    assert joint_arguments.output_dir is None
    assert se3_arguments.output_dir is None
