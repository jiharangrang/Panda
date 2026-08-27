"""Panda SE3NN none 학습 실행 경로 테스트."""

import importlib.util
import json
import sys
from pathlib import Path

import matplotlib.image as mpimg
import numpy as np
import pytest
import torch

from snu_alcd.models.se3_nn import SE3NN

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = PROJECT_ROOT / "scripts" / "panda_7dof" / "train_joint_nn.py"
MODULE_NAME = "train_panda_se3_nn"
MODULE_SPEC = importlib.util.spec_from_file_location(MODULE_NAME, SCRIPT_PATH)
if MODULE_SPEC is None or MODULE_SPEC.loader is None:
    raise RuntimeError(f"failed to load Panda none script: {SCRIPT_PATH}")
TRAINING_MODULE = importlib.util.module_from_spec(MODULE_SPEC)
sys.modules[MODULE_NAME] = TRAINING_MODULE
MODULE_SPEC.loader.exec_module(TRAINING_MODULE)

PandaJointNNTrainingSettings = TRAINING_MODULE.PandaJointNNTrainingSettings
run_panda_se3_nn_training = TRAINING_MODULE.run_panda_se3_nn_training


def _write_small_training_dataset(
    path: Path,
    *,
    sample_count: int = 64,
) -> Path:
    """SE3NN 실행기 smoke test용 작은 Panda 거리 NPZ를 만든다."""
    random_generator = np.random.default_rng(37)
    joint_angles = random_generator.uniform(
        -1.0,
        1.0,
        size=(sample_count, 7),
    )
    coefficients = np.array([0.30, -0.20, 0.15, -0.10, 0.05, 0.25, -0.35])
    distances = (joint_angles @ coefficients + 0.02).reshape(-1, 1)
    np.savez_compressed(
        path,
        joint_angles=joint_angles,
        distances=distances,
    )
    return path


@pytest.fixture()
def small_se3_training_run(tmp_path: Path) -> tuple[object, Path, Path]:
    """작은 CPU SE3NN 학습 결과를 저장 검증 테스트가 공유한다."""
    dataset_path = _write_small_training_dataset(tmp_path / "training.npz")
    output_directory = tmp_path / "stage9_8"
    result = run_panda_se3_nn_training(
        training_dataset_path=dataset_path,
        output_directory=output_directory,
        settings=PandaJointNNTrainingSettings(
            epochs=2,
            batch_size=16,
            learning_rate=1e-3,
            random_seed=3,
            requested_device="cpu",
            log_every=1,
        ),
    )

    return result, dataset_path, output_directory


def test_se3_none_uses_the_same_default_training_budget_as_joint_none() -> None:
    """표현 비교를 위해 SE3NN도 JointNN과 동일한 기본 조건을 사용한다."""
    settings = PandaJointNNTrainingSettings()

    assert settings.epochs == 20_000
    assert settings.batch_size == 10_000
    assert settings.learning_rate == pytest.approx(5e-4)
    assert settings.random_seed == 0
    assert settings.float32_matmul_precision == "highest"


def test_se3_training_saves_restorable_checkpoint_and_artifacts(
    small_se3_training_run: tuple[object, Path, Path],
) -> None:
    """학습 결과가 SE3NN 전용 이름으로 저장되고 다시 불러와진다."""
    result, dataset_path, output_directory = small_se3_training_run

    assert {path.name for path in output_directory.iterdir()} == {
        "se3_nn_none.pt",
        "training_summary.json",
        "loss_curve.png",
    }
    checkpoint = torch.load(result.checkpoint_path, weights_only=True)
    assert checkpoint["model_name"] == "SE3NN"
    assert checkpoint["joint_input_dimension"] == 7
    assert checkpoint["feature_dimension"] == 84
    assert checkpoint["hidden_dimensions"] == (128, 128, 128, 128)
    assert checkpoint["training_settings"]["epochs"] == 2
    assert checkpoint["training_dataset_path"] == str(dataset_path.resolve())
    assert len(checkpoint["training_dataset_sha256"]) == 64
    assert checkpoint["optimizer_step_count"] == 8
    assert np.isfinite(checkpoint["final_training_loss"])

    restored_model = SE3NN()
    restored_model.load_state_dict(checkpoint["model_state_dict"])
    assert restored_model(torch.zeros((3, 7))).shape == (3, 1)

    rendered_image = mpimg.imread(result.loss_curve_path)
    assert rendered_image.ndim == 3
    assert rendered_image.shape[0] > 100
    assert rendered_image.shape[1] > 100


def test_se3_summary_records_representation_and_execution_contract(
    small_se3_training_run: tuple[object, Path, Path],
) -> None:
    """요약이 관절 입력과 SE(3) 특징 차원을 구분해서 기록한다."""
    result, dataset_path, _ = small_se3_training_run
    with result.summary_path.open(encoding="utf-8") as summary_file:
        summary = json.load(summary_file)

    assert summary["training_dataset"]["path"] == str(dataset_path.resolve())
    assert summary["training_dataset"]["sample_count"] == 64
    assert summary["training_dataset"]["joint_angles_shape"] == [64, 7]
    assert summary["training_dataset"]["distances_shape"] == [64, 1]
    assert summary["model"] == {
        "name": "SE3NN",
        "joint_input_dimension": 7,
        "feature_dimension": 84,
        "hidden_dimensions": [128, 128, 128, 128],
        "parameter_count": 60_545,
    }
    assert summary["training"]["optimizer"] == "Adam"
    assert summary["training"]["loss"] == "MSE"
    assert summary["training"]["optimizer_step_count"] == 8
    assert len(summary["training"]["training_losses"]) == 2
    assert summary["execution"]["selected_device"] == "cpu"
    assert summary["execution"]["training_backend"] == "dataloader"
    assert summary["execution"]["float32_matmul_precision"] == "highest"


def test_existing_se3_result_is_not_overwritten_or_loaded_by_default(
    small_se3_training_run: tuple[object, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """기존 SE3NN 결과가 있으면 데이터 로딩 전에 즉시 중단한다."""
    _, dataset_path, output_directory = small_se3_training_run

    def fail_if_loaded(*args: object, **kwargs: object) -> object:
        raise AssertionError(f"unexpected dataset load: {args}, {kwargs}")

    monkeypatch.setattr(TRAINING_MODULE, "_load_training_dataset", fail_if_loaded)
    with pytest.raises(FileExistsError, match="without --overwrite"):
        run_panda_se3_nn_training(
            training_dataset_path=dataset_path,
            output_directory=output_directory,
            settings=PandaJointNNTrainingSettings(
                epochs=1,
                batch_size=16,
                requested_device="cpu",
            ),
        )


def test_cli_selects_se3_without_changing_the_joint_default() -> None:
    """기존 명령은 JointNN이고 명시한 경우에만 SE3NN이 선택된다."""
    parser = TRAINING_MODULE._build_argument_parser()

    joint_arguments = parser.parse_args([])
    se3_arguments = parser.parse_args(["--model", "se3"])
    tf32_arguments = parser.parse_args(
        ["--model", "se3", "--float32-matmul-precision", "high"]
    )

    assert joint_arguments.model == "joint"
    assert se3_arguments.model == "se3"
    assert tf32_arguments.float32_matmul_precision == "high"
    assert joint_arguments.output_dir is None
    assert se3_arguments.output_dir is None
