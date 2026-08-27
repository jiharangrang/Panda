"""Panda JointNN active 학습 runner 테스트."""

import hashlib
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
SCRIPT_PATH = (
    PROJECT_ROOT / "scripts" / "panda_7dof" / "train_active_joint_nn.py"
)
MODULE_NAME = "train_panda_active_joint_nn"
MODULE_SPEC = importlib.util.spec_from_file_location(MODULE_NAME, SCRIPT_PATH)
if MODULE_SPEC is None or MODULE_SPEC.loader is None:
    raise RuntimeError(f"failed to load Panda active script: {SCRIPT_PATH}")
TRAINING_MODULE = importlib.util.module_from_spec(MODULE_SPEC)
sys.modules[MODULE_NAME] = TRAINING_MODULE
MODULE_SPEC.loader.exec_module(TRAINING_MODULE)

PandaActiveTrainingSettings = TRAINING_MODULE.PandaActiveTrainingSettings
run_panda_joint_nn_active_training = (
    TRAINING_MODULE.run_panda_joint_nn_active_training
)
run_panda_se3_nn_active_training = (
    TRAINING_MODULE.run_panda_se3_nn_active_training
)


def _write_small_training_dataset(
    path: Path,
    *,
    sample_count: int = 8,
) -> Path:
    """행 교체를 확인할 수 있는 작은 Panda 형식 NPZ를 만든다."""
    random_generator = np.random.default_rng(59)
    joint_angles = random_generator.uniform(
        -0.8,
        0.8,
        size=(sample_count, 7),
    )
    distances = (
        0.2 * joint_angles[:, :1] - 0.1 * joint_angles[:, 1:2]
    )
    nearest_sources = np.where(
        distances[:, 0] < 0.0,
        "self",
        "environment",
    )
    joint_limits = np.tile(np.array([[-1.0, 1.0]]), (7, 1))
    np.savez_compressed(
        path,
        joint_angles=joint_angles,
        distances=distances,
        nearest_sources=nearest_sources,
        joint_limits=joint_limits,
    )
    return path


def _write_fake_urdf(path: Path) -> Path:
    """주입한 GT 테스트에서 provenance hash로만 쓸 파일을 만든다."""
    path.write_text("<robot name='test_panda'/>\n", encoding="utf-8")
    return path


def _cpu_settings(
    *,
    active_rounds: int = 2,
    epochs_per_round: int = 1,
) -> object:
    """빠른 상태 전이 테스트용 CPU 설정을 반환한다."""
    return PandaActiveTrainingSettings(
        active_rounds=active_rounds,
        epochs_per_round=epochs_per_round,
        number_of_new_samples=3,
        batch_size=4,
        learning_rate=1e-3,
        sigma_e=0.1,
        proposal_scale=0.05,
        minimum_uniform_value=0.8,
        maximum_mcmc_steps=1,
        number_of_workers=1,
        random_seed=61,
        requested_device="cpu",
        cuda_fast_path=False,
        log_every=1,
    )


def _fake_boundary_sampler(
    _model: torch.nn.Module,
    joint_limits: np.ndarray,
    number_of_samples: int,
    seed: int,
) -> np.ndarray:
    """seed별로 달라지는 유효한 경계 표본 모형을 만든다."""
    random_generator = np.random.default_rng(seed)
    return random_generator.uniform(
        joint_limits[:, 0] * 0.7,
        joint_limits[:, 1] * 0.7,
        size=(number_of_samples, 7),
    )


def _fake_ground_truth(
    joint_angles: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """가벼운 결정적 signed-distance와 출처를 반환한다."""
    distances = (
        0.25 * joint_angles[:, :1] + 0.1 * joint_angles[:, 1:2]
    )
    sources = np.where(
        distances[:, 0] < 0.0,
        "self",
        "environment",
    )
    return distances, sources


def _read_json(path: Path) -> dict[str, object]:
    """테스트 JSON을 object로 읽는다."""
    with path.open(encoding="utf-8") as input_file:
        value = json.load(input_file)
    assert isinstance(value, dict)
    return value


def test_defaults_match_paper_following_panda_active_protocol() -> None:
    """논문 추종 Panda active 예산과 Linux 실행 기본값을 고정한다."""
    settings = PandaActiveTrainingSettings()

    assert settings.active_rounds == 20
    assert settings.epochs_per_round == 1_000
    assert settings.number_of_new_samples == 100_000
    assert settings.batch_size == 10_000
    assert settings.learning_rate == pytest.approx(5e-4)
    assert settings.sigma_e == pytest.approx(0.1)
    assert settings.proposal_scale == pytest.approx(0.05)
    assert settings.minimum_uniform_value == pytest.approx(0.8)
    assert settings.maximum_mcmc_steps == 1_000
    assert settings.number_of_workers == 8
    assert settings.requested_device == "cuda"
    assert settings.cuda_fast_path is True


def test_two_round_run_preserves_size_and_saves_reproducible_artifacts(
    tmp_path: Path,
) -> None:
    """두 회차가 dataset 크기·학습 상태·provenance를 보존한다."""
    dataset_path = _write_small_training_dataset(tmp_path / "training.npz")
    urdf_path = _write_fake_urdf(tmp_path / "panda.urdf")
    output_directory = tmp_path / "active_output"

    result = run_panda_joint_nn_active_training(
        training_dataset_path=dataset_path,
        output_directory=output_directory,
        urdf_path=urdf_path,
        settings=_cpu_settings(active_rounds=2, epochs_per_round=2),
        boundary_sampling_function=_fake_boundary_sampler,
        ground_truth_batch_function=_fake_ground_truth,
    )

    state = _read_json(result.state_path)
    assert state["phase"] == "complete"
    assert state["completed_rounds"] == 2
    assert state["round_index"] == 3
    assert result.summary["training"]["completed_epochs"] == 4
    assert result.summary["training"]["optimizer_step_count"] == 8
    assert len(result.summary["rounds"]) == 2
    assert result.summary["final_dataset"]["sample_count"] == 8
    assert result.summary["final_dataset"]["joint_angles_shape"] == [8, 7]
    assert result.summary["execution"]["selected_device"] == "cpu"
    assert result.summary["execution"]["total_recorded_phase_seconds"] >= 0.0
    assert result.summary["dataset_state_retention"] == {
        "policy": "latest_only",
        "current_state_artifact": "run_state.json:current_dataset",
        "intermediate_reconstruction": (
            "initial_dataset + ordered rounds[].artifacts.update"
        ),
    }

    artifact_records = list(result.summary["artifacts"].values())
    for round_summary in result.summary["rounds"]:
        assert round_summary["dataset"]["state_snapshot_retention"] == (
            "latest_only"
        )
        assert "dataset" not in round_summary["artifacts"]
        artifact_records.extend(round_summary["artifacts"].values())
    for record in artifact_records:
        artifact_path = output_directory / record["path"]
        assert artifact_path.is_file()
        assert hashlib.sha256(artifact_path.read_bytes()).hexdigest() == (
            record["sha256"]
        )
    assert not (
        output_directory / "state" / "dataset_round_001.npz"
    ).exists()
    assert (
        output_directory / "state" / "dataset_round_002.npz"
    ).is_file()

    with np.load(result.final_dataset_path, allow_pickle=False) as final_data:
        assert final_data["joint_angles"].shape == (8, 7)
        assert final_data["distances"].shape == (8, 1)
        assert final_data["nearest_sources"].shape == (8,)
        assert set(final_data["nearest_sources"]) <= {"self", "environment"}
    checkpoint = torch.load(result.checkpoint_path, weights_only=True)
    assert checkpoint["input_dimension"] == 7
    assert checkpoint["hidden_dimensions"] == (128, 128, 128, 128)
    assert checkpoint["completed_epochs"] == 4
    assert checkpoint["optimizer_step_count"] == 8
    assert len(checkpoint["model_state_dict"]) > 0
    assert len(result.summary["artifacts"]["run_state"]["sha256"]) == 64

    rendered_image = mpimg.imread(result.loss_curve_path)
    assert rendered_image.ndim == 3
    assert rendered_image.shape[0] > 100
    assert rendered_image.shape[1] > 100


def test_se3_active_run_preserves_size_and_saves_restorable_checkpoint(
    tmp_path: Path,
) -> None:
    """SE3NN도 같은 active 흐름에서 표현 메타데이터를 보존한다."""
    dataset_path = _write_small_training_dataset(tmp_path / "training.npz")
    urdf_path = _write_fake_urdf(tmp_path / "panda.urdf")
    output_directory = tmp_path / "se3_active_output"

    result = run_panda_se3_nn_active_training(
        training_dataset_path=dataset_path,
        output_directory=output_directory,
        urdf_path=urdf_path,
        settings=_cpu_settings(active_rounds=1, epochs_per_round=1),
        boundary_sampling_function=_fake_boundary_sampler,
        ground_truth_batch_function=_fake_ground_truth,
    )

    assert isinstance(result.model, SE3NN)
    assert result.checkpoint_path.name == "se3_nn_active.pt"
    assert result.summary["config"]["model"] == {
        "name": "SE3NN",
        "joint_input_dimension": 7,
        "feature_dimension": 84,
        "hidden_dimensions": [128, 128, 128, 128],
    }
    assert result.summary["final_dataset"]["sample_count"] == 8

    checkpoint = torch.load(result.checkpoint_path, weights_only=True)
    assert checkpoint["model_name"] == "SE3NN"
    assert checkpoint["joint_input_dimension"] == 7
    assert checkpoint["feature_dimension"] == 84
    assert checkpoint["completed_epochs"] == 1

    restored_model = SE3NN(
        hidden_dimensions=tuple(checkpoint["hidden_dimensions"]),
    )
    restored_model.load_state_dict(checkpoint["model_state_dict"])
    predictions = restored_model(torch.zeros((2, 7), dtype=torch.float32))
    assert predictions.shape == (2, 1)
    assert torch.isfinite(predictions).all()


def test_se3_resume_from_sampled_phase_keeps_model_representation(
    tmp_path: Path,
) -> None:
    """SE3NN 재개는 저장된 sample부터 같은 모델 상태로 이어간다."""
    dataset_path = _write_small_training_dataset(tmp_path / "training.npz")
    urdf_path = _write_fake_urdf(tmp_path / "panda.urdf")
    output_directory = tmp_path / "se3_active_output"
    settings = _cpu_settings(active_rounds=1, epochs_per_round=1)

    def failing_ground_truth(
        _joint_angles: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        raise RuntimeError("injected SE3 labeling failure")

    with pytest.raises(RuntimeError, match="injected SE3 labeling failure"):
        run_panda_se3_nn_active_training(
            training_dataset_path=dataset_path,
            output_directory=output_directory,
            urdf_path=urdf_path,
            settings=settings,
            boundary_sampling_function=_fake_boundary_sampler,
            ground_truth_batch_function=failing_ground_truth,
        )

    state = _read_json(output_directory / "run_state.json")
    assert state["phase"] == "sampled"

    def fail_if_resampled(*_arguments: object) -> np.ndarray:
        raise AssertionError("SE3 resume unexpectedly repeated sampling")

    result = run_panda_se3_nn_active_training(
        training_dataset_path=dataset_path,
        output_directory=output_directory,
        urdf_path=urdf_path,
        settings=settings,
        resume=True,
        boundary_sampling_function=fail_if_resampled,
        ground_truth_batch_function=_fake_ground_truth,
    )

    assert isinstance(result.model, SE3NN)
    assert result.summary["training"]["completed_epochs"] == 1
    assert _read_json(result.state_path)["phase"] == "complete"


def test_resume_from_sampled_phase_does_not_retrain_or_resample(
    tmp_path: Path,
) -> None:
    """GT 실패 후 resume는 저장한 sample부터 이어서 처리한다."""
    dataset_path = _write_small_training_dataset(tmp_path / "training.npz")
    urdf_path = _write_fake_urdf(tmp_path / "panda.urdf")
    output_directory = tmp_path / "active_output"
    settings = _cpu_settings(active_rounds=1, epochs_per_round=1)
    sampling_calls = 0

    def recording_sampler(
        model: torch.nn.Module,
        limits: np.ndarray,
        number_of_samples: int,
        seed: int,
    ) -> np.ndarray:
        nonlocal sampling_calls
        sampling_calls += 1
        return _fake_boundary_sampler(model, limits, number_of_samples, seed)

    def failing_ground_truth(
        _joint_angles: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        raise RuntimeError("injected labeling failure")

    with pytest.raises(RuntimeError, match="injected labeling failure"):
        run_panda_joint_nn_active_training(
            training_dataset_path=dataset_path,
            output_directory=output_directory,
            urdf_path=urdf_path,
            settings=settings,
            boundary_sampling_function=recording_sampler,
            ground_truth_batch_function=failing_ground_truth,
        )

    interrupted_state = _read_json(output_directory / "run_state.json")
    assert interrupted_state["phase"] == "sampled"
    interrupted_checkpoint_path = (
        output_directory / interrupted_state["trainer_checkpoint"]["path"]
    )
    interrupted_checkpoint = torch.load(
        interrupted_checkpoint_path,
        weights_only=True,
    )
    assert interrupted_checkpoint["completed_epochs"] == 1
    assert sampling_calls == 1

    def fail_if_resampled(*_arguments: object) -> np.ndarray:
        raise AssertionError("resume unexpectedly repeated boundary sampling")

    result = run_panda_joint_nn_active_training(
        training_dataset_path=dataset_path,
        output_directory=output_directory,
        urdf_path=urdf_path,
        settings=settings,
        resume=True,
        boundary_sampling_function=fail_if_resampled,
        ground_truth_batch_function=_fake_ground_truth,
    )

    assert result.summary["training"]["completed_epochs"] == 1
    assert result.summary["training"]["optimizer_step_count"] == 2
    assert _read_json(result.state_path)["phase"] == "complete"
    assert sampling_calls == 1


def test_resume_rejects_changed_experiment_settings(tmp_path: Path) -> None:
    """중단 run에 다른 학습률로 이어붙이는 실험 혼합을 막는다."""
    dataset_path = _write_small_training_dataset(tmp_path / "training.npz")
    urdf_path = _write_fake_urdf(tmp_path / "panda.urdf")
    output_directory = tmp_path / "active_output"
    settings = _cpu_settings(active_rounds=1, epochs_per_round=1)

    with pytest.raises(RuntimeError, match="stop after sampling"):
        run_panda_joint_nn_active_training(
            training_dataset_path=dataset_path,
            output_directory=output_directory,
            urdf_path=urdf_path,
            settings=settings,
            boundary_sampling_function=_fake_boundary_sampler,
            ground_truth_batch_function=lambda _angles: (_ for _ in ()).throw(
                RuntimeError("stop after sampling")
            ),
        )

    mismatched_settings = PandaActiveTrainingSettings(
        **{
            **TRAINING_MODULE.asdict(settings),
            "learning_rate": 2e-3,
        }
    )
    with pytest.raises(ValueError, match="configuration does not match"):
        run_panda_joint_nn_active_training(
            training_dataset_path=dataset_path,
            output_directory=output_directory,
            urdf_path=urdf_path,
            settings=mismatched_settings,
            resume=True,
            boundary_sampling_function=_fake_boundary_sampler,
            ground_truth_batch_function=_fake_ground_truth,
        )


def test_fresh_run_refuses_nonempty_output_before_loading_data(
    tmp_path: Path,
) -> None:
    """기존 active 증거를 --resume 없이 덮어쓰지 않는다."""
    dataset_path = _write_small_training_dataset(tmp_path / "training.npz")
    urdf_path = _write_fake_urdf(tmp_path / "panda.urdf")
    output_directory = tmp_path / "active_output"
    output_directory.mkdir()
    (output_directory / "evidence.txt").write_text("keep\n", encoding="utf-8")

    with pytest.raises(FileExistsError, match="without --resume"):
        run_panda_joint_nn_active_training(
            training_dataset_path=dataset_path,
            output_directory=output_directory,
            urdf_path=urdf_path,
            settings=_cpu_settings(active_rounds=1),
            boundary_sampling_function=_fake_boundary_sampler,
            ground_truth_batch_function=_fake_ground_truth,
        )


def test_invalid_boundary_shape_stops_in_trained_phase(tmp_path: Path) -> None:
    """잘못된 MCMC 출력은 trainer checkpoint 뒤, GT 호출 전에 멈춘다."""
    dataset_path = _write_small_training_dataset(tmp_path / "training.npz")
    urdf_path = _write_fake_urdf(tmp_path / "panda.urdf")
    output_directory = tmp_path / "active_output"
    ground_truth_called = False

    def wrong_shape_sampler(*_arguments: object) -> np.ndarray:
        return np.zeros((3, 6), dtype=float)

    def recording_ground_truth(
        joint_angles: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        nonlocal ground_truth_called
        ground_truth_called = True
        return _fake_ground_truth(joint_angles)

    with pytest.raises(ValueError, match="sampler must return shape"):
        run_panda_joint_nn_active_training(
            training_dataset_path=dataset_path,
            output_directory=output_directory,
            urdf_path=urdf_path,
            settings=_cpu_settings(active_rounds=1),
            boundary_sampling_function=wrong_shape_sampler,
            ground_truth_batch_function=recording_ground_truth,
        )

    state = _read_json(output_directory / "run_state.json")
    assert state["phase"] == "trained"
    assert not ground_truth_called
