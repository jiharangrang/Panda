"""Panda JointNN none baseline 학습 실행기 테스트."""

import importlib.util
import json
import sys
from pathlib import Path

import matplotlib.image as mpimg
import numpy as np
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = PROJECT_ROOT / "scripts" / "panda_7dof" / "train_joint_nn.py"
MODULE_NAME = "train_panda_joint_nn"
MODULE_SPEC = importlib.util.spec_from_file_location(MODULE_NAME, SCRIPT_PATH)
if MODULE_SPEC is None or MODULE_SPEC.loader is None:
    raise RuntimeError(f"failed to load Panda JointNN script: {SCRIPT_PATH}")
TRAINING_MODULE = importlib.util.module_from_spec(MODULE_SPEC)
sys.modules[MODULE_NAME] = TRAINING_MODULE
MODULE_SPEC.loader.exec_module(TRAINING_MODULE)

PandaJointNNTrainingSettings = TRAINING_MODULE.PandaJointNNTrainingSettings
make_progress_callback = TRAINING_MODULE.make_progress_callback
run_panda_joint_nn_training = TRAINING_MODULE.run_panda_joint_nn_training
select_training_device = TRAINING_MODULE.select_training_device
select_training_backend = TRAINING_MODULE.select_training_backend


def _write_small_training_dataset(
    path: Path,
    *,
    sample_count: int = 64,
) -> Path:
    """스크립트 smoke test용 7차원 거리 회귀 NPZ를 만든다."""
    random_generator = np.random.default_rng(29)
    joint_angles = random_generator.uniform(
        -1.0,
        1.0,
        size=(sample_count, 7),
    )
    coefficients = np.array(
        [0.30, -0.20, 0.15, -0.10, 0.05, 0.25, -0.35]
    )
    distances = (joint_angles @ coefficients + 0.02).reshape(-1, 1)
    nearest_sources = np.full(sample_count, "self")
    joint_limits = np.column_stack(
        (np.full(7, -1.0), np.full(7, 1.0))
    )
    np.savez_compressed(
        path,
        joint_angles=joint_angles,
        distances=distances,
        nearest_sources=nearest_sources,
        joint_limits=joint_limits,
    )
    return path


@pytest.fixture()
def small_training_run(tmp_path: Path) -> tuple[object, Path, Path]:
    """작은 CPU 학습 결과를 여러 저장 검증 테스트가 공유한다."""
    dataset_path = _write_small_training_dataset(tmp_path / "training.npz")
    output_directory = tmp_path / "stage9_4"
    result = run_panda_joint_nn_training(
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


def test_default_settings_match_paper_following_none_baseline() -> None:
    """기본 네트워크 학습 예산은 합의한 논문 추종 값을 사용한다."""
    settings = PandaJointNNTrainingSettings()

    assert settings.epochs == 20_000
    assert settings.batch_size == 10_000
    assert settings.learning_rate == pytest.approx(5e-4)
    assert settings.random_seed == 0
    assert settings.requested_device == "auto"
    assert settings.cuda_fast_path is False
    assert settings.float32_matmul_precision == "highest"


def test_training_run_saves_checkpoint_summary_and_loss_curve(
    small_training_run: tuple[object, Path, Path],
) -> None:
    """작은 NPZ 학습이 세 결과 파일과 복원 가능한 checkpoint를 만든다."""
    result, dataset_path, output_directory = small_training_run

    assert {path.name for path in output_directory.iterdir()} == {
        "joint_nn_none.pt",
        "training_summary.json",
        "loss_curve.png",
    }
    checkpoint = torch.load(result.checkpoint_path, weights_only=True)
    assert checkpoint["input_dimension"] == 7
    assert checkpoint["hidden_dimensions"] == (128, 128, 128, 128)
    assert checkpoint["training_settings"]["epochs"] == 2
    assert checkpoint["training_dataset_path"] == str(dataset_path.resolve())
    assert len(checkpoint["training_dataset_sha256"]) == 64
    assert checkpoint["optimizer_step_count"] == 8
    assert np.isfinite(checkpoint["final_training_loss"])

    rendered_image = mpimg.imread(result.loss_curve_path)
    assert rendered_image.ndim == 3
    assert rendered_image.shape[0] > 100
    assert rendered_image.shape[1] > 100


def test_summary_records_data_model_training_and_cpu_execution(
    small_training_run: tuple[object, Path, Path],
) -> None:
    """JSON이 데이터 provenance와 실제 학습 계약을 기록한다."""
    result, dataset_path, _ = small_training_run
    with result.summary_path.open(encoding="utf-8") as summary_file:
        summary = json.load(summary_file)

    assert summary["training_dataset"]["path"] == str(dataset_path.resolve())
    assert summary["training_dataset"]["sample_count"] == 64
    assert summary["training_dataset"]["joint_angles_shape"] == [64, 7]
    assert summary["training_dataset"]["distances_shape"] == [64, 1]
    assert summary["model"] == {
        "name": "JointNN",
        "input_dimension": 7,
        "hidden_dimensions": [128, 128, 128, 128],
        "parameter_count": 50_689,
    }
    assert summary["training"]["optimizer"] == "Adam"
    assert summary["training"]["loss"] == "MSE"
    assert summary["training"]["optimizer_step_count"] == 8
    assert len(summary["training"]["training_losses"]) == 2
    assert summary["execution"]["selected_device"] == "cpu"
    assert summary["execution"]["device_name"] == "CPU"
    assert summary["execution"]["elapsed_seconds"] > 0.0
    assert summary["execution"]["training_backend"] == "dataloader"
    assert summary["execution"]["cuda_fast_path"] is False
    assert summary["execution"]["gpu_resident_dataset"] is False
    assert summary["execution"]["fused_adam"] is False
    assert summary["execution"]["torch_compile"] is False
    assert summary["execution"]["float32_matmul_precision"] == "highest"


def test_existing_result_is_not_overwritten_or_loaded_by_default(
    small_training_run: tuple[object, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """기존 결과가 있으면 학습 데이터 로딩 전에 즉시 중단한다."""
    _, dataset_path, output_directory = small_training_run

    def fail_if_loaded(*args: object, **kwargs: object) -> object:
        raise AssertionError(f"unexpected dataset load: {args}, {kwargs}")

    monkeypatch.setattr(TRAINING_MODULE, "_load_training_dataset", fail_if_loaded)
    with pytest.raises(FileExistsError, match="without --overwrite"):
        run_panda_joint_nn_training(
            training_dataset_path=dataset_path,
            output_directory=output_directory,
            settings=PandaJointNNTrainingSettings(
                epochs=1,
                batch_size=16,
                requested_device="cpu",
            ),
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
                "distances": np.zeros((3, 1)),
            },
            "distances must have shape",
        ),
    ],
)
def test_invalid_training_npz_is_rejected(
    tmp_path: Path,
    arrays: dict[str, np.ndarray],
    message: str,
) -> None:
    """필수 배열이 없거나 Panda 형태가 아니면 학습 전에 거부한다."""
    dataset_path = tmp_path / "invalid.npz"
    np.savez_compressed(dataset_path, **arrays)

    with pytest.raises(ValueError, match=message):
        run_panda_joint_nn_training(
            training_dataset_path=dataset_path,
            output_directory=tmp_path / "outputs",
            settings=PandaJointNNTrainingSettings(
                epochs=1,
                batch_size=4,
                requested_device="cpu",
            ),
        )


def test_explicit_cpu_device_is_always_available() -> None:
    """원격 smoke test에서도 명시적 CPU 선택을 재현할 수 있다."""
    assert select_training_device("cpu") == torch.device("cpu")


def test_cuda_fast_backend_requires_cuda_device() -> None:
    """fast path는 CPU fallback을 허용하지 않는다."""
    with pytest.raises(RuntimeError, match="requires a CUDA device"):
        select_training_backend(
            cuda_fast_path=True,
            device=torch.device("cpu"),
        )


def test_backend_selection_preserves_standard_path_and_names_cuda_fast() -> None:
    """실행 summary에 기록할 backend 이름을 설정에 맞게 선택한다."""
    assert (
        select_training_backend(
            cuda_fast_path=False,
            device=torch.device("cpu"),
        )
        == "dataloader"
    )
    assert (
        select_training_backend(
            cuda_fast_path=True,
            device=torch.device("cuda"),
        )
        == "cuda_resident_fused_compile"
    )


def test_progress_callback_prints_first_interval_and_last_epoch(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """tmux 진행 로그는 첫 epoch, 간격 epoch와 마지막 epoch를 출력한다."""
    callback = make_progress_callback(total_epochs=5, log_every=2)

    for epoch in range(1, 6):
        callback(epoch, 0.1 / epoch)

    output = capsys.readouterr().out
    assert "epoch 1/5" in output
    assert "epoch 2/5" in output
    assert "epoch 3/5" not in output
    assert "epoch 4/5" in output
    assert "epoch 5/5" in output


@pytest.mark.parametrize(
    ("keyword_arguments", "error_type", "message"),
    [
        ({"epochs": 0}, ValueError, "epochs must be positive"),
        ({"batch_size": 0}, ValueError, "batch_size must be positive"),
        (
            {"learning_rate": float("nan")},
            ValueError,
            "learning_rate must be a positive finite value",
        ),
        ({"random_seed": -1}, ValueError, "random_seed must be nonnegative"),
        ({"log_every": 0}, ValueError, "log_every must be positive"),
        (
            {"requested_device": "tpu"},
            ValueError,
            "requested_device must be one of",
        ),
        (
            {"cuda_fast_path": 1},
            TypeError,
            "cuda_fast_path must be a bool",
        ),
        (
            {"float32_matmul_precision": "medium"},
            ValueError,
            "float32_matmul_precision must be one of",
        ),
    ],
)
def test_invalid_training_settings_are_rejected(
    keyword_arguments: dict[str, object],
    error_type: type[Exception],
    message: str,
) -> None:
    """실행 전에 잘못된 학습 설정을 명확하게 거부한다."""
    with pytest.raises(error_type, match=message):
        PandaJointNNTrainingSettings(**keyword_arguments)
