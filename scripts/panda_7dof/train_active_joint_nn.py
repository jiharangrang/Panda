"""Panda JointNN 또는 SE3NN을 논문 설정의 active 절차로 학습한다."""

import argparse
import fcntl
import hashlib
import json
import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Any
from uuid import uuid4

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from numpy.typing import ArrayLike, NDArray
from torch import nn

from snu_alcd.active_learning.boundary_sampling import (
    DEFAULT_BOUNDARY_SCALE,
    DEFAULT_MAXIMUM_STEPS,
    DEFAULT_MINIMUM_UNIFORM_VALUE,
    DEFAULT_PROPOSAL_SCALE,
    sample_boundary_configurations,
)
from snu_alcd.active_learning.panda_7dof import (
    DEFAULT_PANDA_ACTIVE_SAMPLE_COUNT,
    PANDA_COLLISION_SOURCES,
    PandaGroundTruthBatchFunction,
    replace_panda_active_dataset_samples,
)
from snu_alcd.data.panda_7dof import (
    PANDA_ARM_DOF,
    PANDA_NEAREST_SOURCE_DTYPE,
)
from snu_alcd.data.panda_7dof_parallel import (
    calculate_panda_7dof_collision_batch_parallel,
)
from snu_alcd.models.joint_nn import DEFAULT_HIDDEN_DIMENSIONS, JointNN
from snu_alcd.models.se3_nn import PANDA_SE3_FEATURE_DIMENSION, SE3NN
from snu_alcd.simulation.panda_model import DEFAULT_PANDA_URDF_PATH
from snu_alcd.training.iterative_fixed_dataset import (
    GlobalEpochEndCallback,
    IterativeFixedDatasetTrainer,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TRAINING_DATASET_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "stage9_3_panda_uniform_hybrid_train_n1000000_w8_seed0"
    / "uniform_dataset.npz"
)
DEFAULT_OUTPUT_DIRECTORY = (
    PROJECT_ROOT / "outputs" / "stage9_6_panda_joint_nn_active"
)
DEFAULT_SE3_OUTPUT_DIRECTORY = (
    PROJECT_ROOT / "outputs" / "stage9_10_panda_se3_nn_active"
)
DEFAULT_ACTIVE_ROUNDS = 20
DEFAULT_EPOCHS_PER_ROUND = 1_000
DEFAULT_BATCH_SIZE = 10_000
DEFAULT_LEARNING_RATE = 5e-4
DEFAULT_WORKERS = 8
DEFAULT_RANDOM_SEED = 0
DEFAULT_LOG_EVERY = 10
DEFAULT_NEAR_DISTANCE = 0.1
DATASET_STATE_RETENTION_POLICY = "latest_only"
ACTIVE_RUN_STATE_VERSION = 1
ACTIVE_PHASE_READY = "ready_to_train"
ACTIVE_PHASE_TRAINED = "trained"
ACTIVE_PHASE_SAMPLED = "sampled"
ACTIVE_PHASE_LABELED = "labeled"
ACTIVE_PHASE_COMPLETE = "complete"
ACTIVE_PHASES = frozenset(
    (
        ACTIVE_PHASE_READY,
        ACTIVE_PHASE_TRAINED,
        ACTIVE_PHASE_SAMPLED,
        ACTIVE_PHASE_LABELED,
        ACTIVE_PHASE_COMPLETE,
    )
)
SUPPORTED_DEVICES = ("cuda", "cpu")
SUPPORTED_MODELS = ("joint", "se3")
JOINT_CHECKPOINT_FILENAME = "joint_nn_active.pt"
SE3_CHECKPOINT_FILENAME = "se3_nn_active.pt"

BoundarySamplingFunction = Callable[
    [nn.Module, NDArray[np.float64], int, int],
    ArrayLike,
]


@dataclass(frozen=True)
class PandaActiveTrainingSettings:
    """Panda JointNN active 학습과 sampling의 고정 설정."""

    active_rounds: int = DEFAULT_ACTIVE_ROUNDS
    epochs_per_round: int = DEFAULT_EPOCHS_PER_ROUND
    number_of_new_samples: int = DEFAULT_PANDA_ACTIVE_SAMPLE_COUNT
    batch_size: int = DEFAULT_BATCH_SIZE
    learning_rate: float = DEFAULT_LEARNING_RATE
    sigma_e: float = DEFAULT_BOUNDARY_SCALE
    proposal_scale: float = DEFAULT_PROPOSAL_SCALE
    minimum_uniform_value: float = DEFAULT_MINIMUM_UNIFORM_VALUE
    maximum_mcmc_steps: int = DEFAULT_MAXIMUM_STEPS
    number_of_workers: int = DEFAULT_WORKERS
    random_seed: int = DEFAULT_RANDOM_SEED
    requested_device: str = "cuda"
    cuda_fast_path: bool = True
    log_every: int = DEFAULT_LOG_EVERY

    def __post_init__(self) -> None:
        positive_integer_names = (
            "active_rounds",
            "epochs_per_round",
            "number_of_new_samples",
            "batch_size",
            "maximum_mcmc_steps",
            "number_of_workers",
            "log_every",
        )
        for name in positive_integer_names:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if (
            isinstance(self.random_seed, bool)
            or not isinstance(self.random_seed, int)
        ):
            raise TypeError("random_seed must be an integer")
        if self.random_seed < 0:
            raise ValueError("random_seed must be nonnegative")
        positive_float_names = (
            "learning_rate",
            "sigma_e",
            "proposal_scale",
        )
        for name in positive_float_names:
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be a positive finite value")
        minimum_uniform = float(self.minimum_uniform_value)
        if (
            not math.isfinite(minimum_uniform)
            or not 0.0 <= minimum_uniform < 1.0
        ):
            raise ValueError(
                "minimum_uniform_value must be in the range [0, 1)"
            )
        if self.requested_device not in SUPPORTED_DEVICES:
            raise ValueError(
                f"requested_device must be one of {SUPPORTED_DEVICES}"
            )
        if not isinstance(self.cuda_fast_path, bool):
            raise TypeError("cuda_fast_path must be a bool")
        if self.cuda_fast_path and self.requested_device != "cuda":
            raise ValueError("CUDA fast path requires requested_device='cuda'")


@dataclass(frozen=True)
class PandaActiveTrainingRun:
    """완료된 active run의 모델·요약·최종 artifact 경로."""

    model: nn.Module
    summary: dict[str, object]
    checkpoint_path: Path
    final_dataset_path: Path
    summary_path: Path
    loss_curve_path: Path
    state_path: Path


def _sha256_file(path: Path) -> str:
    """artifact 식별용 SHA-256을 계산한다."""
    with path.open("rb") as input_file:
        return hashlib.file_digest(input_file, "sha256").hexdigest()


def _artifact_record(path: Path, output_directory: Path) -> dict[str, str]:
    """output 기준 상대 경로와 SHA-256을 JSON 값으로 만든다."""
    return {
        "path": str(path.relative_to(output_directory)),
        "sha256": _sha256_file(path),
    }


def _resolved_artifact_path(
    record: Mapping[str, object],
    output_directory: Path,
) -> Path:
    """state의 상대 경로가 output 밖으로 벗어나지 않는지 확인한다."""
    relative_path = record.get("path")
    expected_sha256 = record.get("sha256")
    if not isinstance(relative_path, str) or not isinstance(
        expected_sha256,
        str,
    ):
        raise ValueError("artifact record must contain path and sha256 strings")
    resolved_output = output_directory.resolve()
    resolved_path = (resolved_output / relative_path).resolve()
    if resolved_path != resolved_output and resolved_output not in (
        resolved_path.parents
    ):
        raise ValueError("artifact path must stay inside output_directory")
    if not resolved_path.is_file():
        raise FileNotFoundError(f"state artifact does not exist: {resolved_path}")
    if _sha256_file(resolved_path) != expected_sha256:
        raise ValueError(f"state artifact SHA-256 mismatch: {resolved_path}")
    return resolved_path


def _temporary_path(path: Path) -> Path:
    """같은 filesystem에서 atomic replace할 임시 경로를 만든다."""
    return path.with_name(f".{path.name}.{uuid4().hex}.tmp")


def _atomic_json_dump(value: object, path: Path) -> None:
    """JSON을 같은 디렉터리의 임시 파일에서 원자적으로 교체한다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = _temporary_path(path)
    try:
        with temporary_path.open("w", encoding="utf-8") as output_file:
            json.dump(value, output_file, indent=2, sort_keys=True)
            output_file.write("\n")
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _atomic_torch_save(value: object, path: Path) -> None:
    """PyTorch checkpoint를 원자적으로 저장한다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = _temporary_path(path)
    try:
        torch.save(value, temporary_path)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _atomic_npz_save(path: Path, **arrays: ArrayLike) -> None:
    """압축 NPZ를 임시 파일에 완성한 후 원자적으로 교체한다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(
        f".{path.stem}.{uuid4().hex}.tmp.npz"
    )
    try:
        np.savez_compressed(temporary_path, **arrays)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


@contextmanager
def _active_run_lock(output_directory: Path) -> Iterator[None]:
    """같은 output에 두 실행기가 동시에 쓰지 못하게 잠근다."""
    lock_path = output_directory / "run.lock"
    with lock_path.open("a+", encoding="utf-8") as lock_file:
        try:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(
                f"another active run is using {output_directory}"
            ) from error
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _validated_dataset_arrays(
    joint_angles: ArrayLike,
    distances: ArrayLike,
    nearest_sources: ArrayLike,
    joint_limits: ArrayLike,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.str_],
    NDArray[np.float64],
]:
    """Panda active dataset의 네 배열 계약을 검증한다."""
    angles = np.asarray(joint_angles, dtype=float)
    distance_array = np.asarray(distances, dtype=float)
    source_array = np.asarray(nearest_sources)
    limits = np.asarray(joint_limits, dtype=float)
    if angles.ndim != 2 or angles.shape[1] != PANDA_ARM_DOF:
        raise ValueError("joint_angles must have shape (number_of_samples, 7)")
    if angles.shape[0] == 0:
        raise ValueError("joint_angles must contain at least one row")
    if distance_array.shape != (angles.shape[0], 1):
        raise ValueError("distances must have shape (number_of_samples, 1)")
    if source_array.shape != (angles.shape[0],):
        raise ValueError("nearest_sources must have shape (number_of_samples,)")
    if not np.issubdtype(source_array.dtype, np.str_):
        raise TypeError("nearest_sources must contain strings")
    invalid_sources = set(np.unique(source_array)).difference(
        PANDA_COLLISION_SOURCES
    )
    if invalid_sources:
        invalid_names = ", ".join(sorted(invalid_sources))
        raise ValueError(f"nearest_sources contains invalid values: {invalid_names}")
    if limits.shape != (PANDA_ARM_DOF, 2):
        raise ValueError("joint_limits must have shape (7, 2)")
    if not np.all(np.isfinite(angles)) or not np.all(
        np.isfinite(distance_array)
    ):
        raise ValueError("joint_angles and distances must be finite")
    if not np.all(np.isfinite(limits)) or np.any(limits[:, 0] >= limits[:, 1]):
        raise ValueError("joint_limits must contain valid finite bounds")
    if np.any(angles < limits[:, 0]) or np.any(angles > limits[:, 1]):
        raise ValueError("joint_angles must stay inside joint_limits")
    return (
        angles,
        distance_array,
        source_array.astype(PANDA_NEAREST_SOURCE_DTYPE, copy=False),
        limits,
    )


def _load_dataset(path: Path) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.str_],
    NDArray[np.float64],
]:
    """NPZ에서 active 학습에 필요한 네 배열을 읽고 검증한다."""
    if not path.is_file():
        raise FileNotFoundError(f"training dataset does not exist: {path}")
    with np.load(path, allow_pickle=False) as dataset:
        required_keys = {
            "joint_angles",
            "distances",
            "nearest_sources",
            "joint_limits",
        }
        missing_keys = required_keys.difference(dataset.files)
        if missing_keys:
            names = ", ".join(sorted(missing_keys))
            raise ValueError(f"training dataset is missing arrays: {names}")
        return _validated_dataset_arrays(
            dataset["joint_angles"],
            dataset["distances"],
            dataset["nearest_sources"],
            dataset["joint_limits"],
        )


def _save_dataset(
    path: Path,
    joint_angles: NDArray[np.float64],
    distances: NDArray[np.float64],
    nearest_sources: NDArray[np.str_],
    joint_limits: NDArray[np.float64],
) -> None:
    """검증된 현재 active dataset을 NPZ로 저장한다."""
    _atomic_npz_save(
        path,
        joint_angles=joint_angles,
        distances=distances,
        nearest_sources=nearest_sources,
        joint_limits=joint_limits,
    )


def _device_name(device: torch.device) -> str:
    """summary에 기록할 실제 학습 장치 이름을 반환한다."""
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    return "CPU"


def _cpu_model_state(model: nn.Module) -> dict[str, torch.Tensor]:
    """장치와 무관하게 읽을 수 있는 모델 parameter snapshot을 만든다."""
    return {
        name: parameter.detach().cpu().clone()
        for name, parameter in model.state_dict().items()
    }


def _make_run_config(
    dataset_path: Path,
    dataset_sha256: str,
    urdf_path: Path,
    urdf_sha256: str,
    settings: PandaActiveTrainingSettings,
    model_config: Mapping[str, object],
) -> dict[str, object]:
    """fresh run과 resume가 공유할 불변 실험 계약을 만든다."""
    return {
        "state_version": ACTIVE_RUN_STATE_VERSION,
        "initial_dataset": {
            "path": str(dataset_path),
            "sha256": dataset_sha256,
        },
        "urdf": {"path": str(urdf_path), "sha256": urdf_sha256},
        "settings": asdict(settings),
        "model": dict(model_config),
    }


def _read_json(path: Path) -> Any:
    """JSON artifact를 읽는다."""
    with path.open(encoding="utf-8") as input_file:
        return json.load(input_file)


def _load_run_state(path: Path) -> dict[str, object]:
    """상태 JSON의 핵심 phase와 round 값을 검증한다."""
    value = _read_json(path)
    if not isinstance(value, dict):
        raise TypeError("run_state.json must contain an object")
    phase = value.get("phase")
    if phase not in ACTIVE_PHASES:
        raise ValueError(f"invalid active run phase: {phase}")
    round_index = value.get("round_index")
    completed_rounds = value.get("completed_rounds")
    if isinstance(round_index, bool) or not isinstance(round_index, int):
        raise TypeError("round_index must be an integer")
    if isinstance(completed_rounds, bool) or not isinstance(
        completed_rounds,
        int,
    ):
        raise TypeError("completed_rounds must be an integer")
    return value


def _default_boundary_sampler(
    settings: PandaActiveTrainingSettings,
    device: torch.device,
) -> BoundarySamplingFunction:
    """현재 모델과 논문 MCMC 설정을 묶은 기본 sampler를 만든다."""
    def sample(
        model: nn.Module,
        joint_limits: NDArray[np.float64],
        number_of_samples: int,
        seed: int,
    ) -> NDArray[np.float32]:
        return sample_boundary_configurations(
            model=model,
            joint_limits=joint_limits,
            number_of_samples=number_of_samples,
            sigma_e=settings.sigma_e,
            proposal_scale=settings.proposal_scale,
            minimum_uniform_value=settings.minimum_uniform_value,
            maximum_steps=settings.maximum_mcmc_steps,
            periodic_joints=np.zeros(PANDA_ARM_DOF, dtype=bool),
            device=device,
            seed=seed,
        )

    return sample


def _default_ground_truth_function(
    urdf_path: Path,
    settings: PandaActiveTrainingSettings,
) -> PandaGroundTruthBatchFunction:
    """Linux CPU worker PyBullet labeling 함수를 만든다."""
    def label(
        joint_angles: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.str_]]:
        return calculate_panda_7dof_collision_batch_parallel(
            joint_angles,
            urdf_path=urdf_path,
            number_of_workers=settings.number_of_workers,
        )

    return label


def make_active_progress_callback(
    *,
    total_epochs: int,
    log_every: int,
) -> GlobalEpochEndCallback:
    """tmux에서 전체 active epoch 진행률을 확인하는 callback을 만든다."""
    start_time = perf_counter()

    def print_progress(epoch: int, loss: float) -> None:
        if epoch == 1 or epoch % log_every == 0 or epoch == total_epochs:
            elapsed = perf_counter() - start_time
            print(
                f"global epoch {epoch}/{total_epochs} | "
                f"loss={loss:.10f} | elapsed={elapsed:.1f}s",
                flush=True,
            )

    return print_progress


def _save_loss_curve(
    losses: Sequence[float],
    path: Path,
    *,
    model_name: str,
) -> None:
    """전체 active epoch의 optimization-time MSE를 저장한다."""
    figure, axis = plt.subplots(figsize=(8.0, 4.8))
    axis.plot(
        np.arange(1, len(losses) + 1),
        losses,
        color="tab:orange",
        linewidth=1.5,
    )
    axis.set_xlabel("Global epoch")
    axis.set_ylabel("Optimization-time training MSE")
    axis.set_title(f"Panda {model_name} Active Training Loss")
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def _round_paths(
    output_directory: Path,
    round_index: int,
) -> dict[str, Path]:
    """한 active round의 phase artifact 경로를 반환한다."""
    prefix = output_directory / "rounds" / f"round_{round_index:03d}"
    return {
        "trainer": prefix.with_name(f"{prefix.name}_trained.pt"),
        "samples": prefix.with_name(f"{prefix.name}_samples.npz"),
        "labels": prefix.with_name(f"{prefix.name}_labels.npz"),
        "update": prefix.with_name(f"{prefix.name}_update.npz"),
        "summary": prefix.with_name(f"{prefix.name}_summary.json"),
    }


def _fresh_state(
    output_directory: Path,
    trainer: IterativeFixedDatasetTrainer,
    joint_angles: NDArray[np.float64],
    distances: NDArray[np.float64],
    nearest_sources: NDArray[np.str_],
    joint_limits: NDArray[np.float64],
) -> dict[str, object]:
    """초기 trainer와 dataset을 저장하고 첫 round 상태를 만든다."""
    trainer_path = output_directory / "state" / "trainer_initial.pt"
    dataset_path = output_directory / "state" / "dataset_round_000.npz"
    _atomic_torch_save(trainer.state_dict(), trainer_path)
    _save_dataset(
        dataset_path,
        joint_angles,
        distances,
        nearest_sources,
        joint_limits,
    )
    return {
        "version": ACTIVE_RUN_STATE_VERSION,
        "phase": ACTIVE_PHASE_READY,
        "round_index": 1,
        "completed_rounds": 0,
        "trainer_checkpoint": _artifact_record(
            trainer_path,
            output_directory,
        ),
        "current_dataset": _artifact_record(
            dataset_path,
            output_directory,
        ),
        "phase_artifacts": {},
    }


def _finalize_run(
    output_directory: Path,
    trainer: IterativeFixedDatasetTrainer,
    config: dict[str, object],
    joint_angles: NDArray[np.float64],
    distances: NDArray[np.float64],
    nearest_sources: NDArray[np.str_],
    joint_limits: NDArray[np.float64],
    invocation_elapsed_seconds: float,
    checkpoint_filename: str,
    checkpoint_metadata: Mapping[str, object],
    model_name: str,
) -> PandaActiveTrainingRun:
    """최종 모델·dataset·summary·loss curve를 저장한다."""
    checkpoint_path = output_directory / checkpoint_filename
    final_dataset_path = output_directory / "active_dataset_final.npz"
    summary_path = output_directory / "training_summary.json"
    loss_curve_path = output_directory / "loss_curve.png"
    settings = config["settings"]
    checkpoint = {
        "model_state_dict": _cpu_model_state(trainer.model),
        "hidden_dimensions": DEFAULT_HIDDEN_DIMENSIONS,
        "training_settings": settings,
        "completed_epochs": trainer.completed_epochs,
        "optimizer_step_count": trainer.optimizer_step_count,
        "final_training_loss": trainer.training_losses[-1],
        "initial_dataset": config["initial_dataset"],
        "urdf": config["urdf"],
        **checkpoint_metadata,
    }
    _atomic_torch_save(checkpoint, checkpoint_path)
    _save_dataset(
        final_dataset_path,
        joint_angles,
        distances,
        nearest_sources,
        joint_limits,
    )
    _save_loss_curve(
        trainer.training_losses,
        loss_curve_path,
        model_name=model_name,
    )

    round_summaries = []
    for round_index in range(1, int(settings["active_rounds"]) + 1):
        summary_file = _round_paths(output_directory, round_index)["summary"]
        round_summaries.append(_read_json(summary_file))
    source_names, source_counts = np.unique(
        nearest_sources,
        return_counts=True,
    )
    source_count_map = {
        str(name): int(count)
        for name, count in zip(source_names, source_counts, strict=True)
    }
    total_phase_seconds = {
        phase_name: float(
            sum(
                float(round_summary["timings_seconds"][phase_name])
                for round_summary in round_summaries
            )
        )
        for phase_name in ("training", "sampling", "labeling", "replacement")
    }
    summary: dict[str, object] = {
        "config": config,
        "training": {
            "completed_epochs": trainer.completed_epochs,
            "optimizer_step_count": trainer.optimizer_step_count,
            "training_losses": list(trainer.training_losses),
            "final_training_loss": trainer.training_losses[-1],
        },
        "final_dataset": {
            "sample_count": int(joint_angles.shape[0]),
            "joint_angles_shape": list(joint_angles.shape),
            "distances_shape": list(distances.shape),
            "nearest_sources_shape": list(nearest_sources.shape),
            "source_counts": source_count_map,
            "near_distance": DEFAULT_NEAR_DISTANCE,
            "near_sample_count": int(
                np.sum(np.abs(distances[:, 0]) <= DEFAULT_NEAR_DISTANCE)
            ),
        },
        "dataset_state_retention": {
            "policy": DATASET_STATE_RETENTION_POLICY,
            "current_state_artifact": "run_state.json:current_dataset",
            "intermediate_reconstruction": (
                "initial_dataset + ordered rounds[].artifacts.update"
            ),
        },
        "execution": {
            "selected_device": str(trainer.device),
            "device_name": _device_name(trainer.device),
            "torch_version": torch.__version__,
            "invocation_elapsed_seconds": invocation_elapsed_seconds,
            "phase_seconds": total_phase_seconds,
            "total_recorded_phase_seconds": float(
                sum(total_phase_seconds.values())
            ),
        },
        "artifacts": {
            "checkpoint": _artifact_record(
                checkpoint_path,
                output_directory,
            ),
            "final_dataset": _artifact_record(
                final_dataset_path,
                output_directory,
            ),
            "loss_curve": _artifact_record(
                loss_curve_path,
                output_directory,
            ),
            "run_state": _artifact_record(
                output_directory / "run_state.json",
                output_directory,
            ),
        },
        "rounds": round_summaries,
    }
    _atomic_json_dump(summary, summary_path)
    return PandaActiveTrainingRun(
        model=trainer.model,
        summary=summary,
        checkpoint_path=checkpoint_path,
        final_dataset_path=final_dataset_path,
        summary_path=summary_path,
        loss_curve_path=loss_curve_path,
        state_path=output_directory / "run_state.json",
    )


def _run_panda_active_training(
    *,
    training_dataset_path: str | Path,
    output_directory: str | Path,
    urdf_path: str | Path = DEFAULT_PANDA_URDF_PATH,
    settings: PandaActiveTrainingSettings | None = None,
    resume: bool = False,
    on_epoch_end: GlobalEpochEndCallback | None = None,
    boundary_sampling_function: BoundarySamplingFunction | None = None,
    ground_truth_batch_function: PandaGroundTruthBatchFunction | None = None,
    model_factory: Callable[[], nn.Module],
    model_config: Mapping[str, object],
    checkpoint_filename: str,
    checkpoint_metadata: Mapping[str, object],
    model_name: str,
) -> PandaActiveTrainingRun:
    """선택한 Panda 모델의 active 학습을 phase별 저장·재개한다."""
    if settings is None:
        settings = PandaActiveTrainingSettings()
    elif not isinstance(settings, PandaActiveTrainingSettings):
        raise TypeError("settings must be PandaActiveTrainingSettings")
    if not isinstance(resume, bool):
        raise TypeError("resume must be a bool")
    if on_epoch_end is not None and not callable(on_epoch_end):
        raise TypeError("on_epoch_end must be callable or None")

    dataset_path = Path(training_dataset_path).expanduser().resolve()
    selected_urdf_path = Path(urdf_path).expanduser().resolve()
    resolved_output = Path(output_directory).expanduser().resolve()
    if not dataset_path.is_file():
        raise FileNotFoundError(f"training dataset does not exist: {dataset_path}")
    if not selected_urdf_path.is_file():
        raise FileNotFoundError(f"Panda URDF does not exist: {selected_urdf_path}")
    if not resume and resolved_output.exists() and any(
        resolved_output.iterdir()
    ):
        raise FileExistsError(
            "refusing to overwrite a nonempty active output without --resume"
        )
    if resume and not resolved_output.is_dir():
        raise FileNotFoundError(
            f"active output does not exist for resume: {resolved_output}"
        )
    resolved_output.mkdir(parents=True, exist_ok=True)
    (resolved_output / "rounds").mkdir(exist_ok=True)
    (resolved_output / "state").mkdir(exist_ok=True)

    dataset_sha256 = _sha256_file(dataset_path)
    urdf_sha256 = _sha256_file(selected_urdf_path)
    expected_config = _make_run_config(
        dataset_path,
        dataset_sha256,
        selected_urdf_path,
        urdf_sha256,
        settings,
        model_config,
    )
    config_path = resolved_output / "run_config.json"
    state_path = resolved_output / "run_state.json"

    with _active_run_lock(resolved_output):
        start_time = perf_counter()
        torch.manual_seed(settings.random_seed)
        if settings.requested_device == "cuda":
            torch.cuda.manual_seed_all(settings.random_seed)
        model = model_factory()
        trainer = IterativeFixedDatasetTrainer(
            model,
            batch_size=settings.batch_size,
            learning_rate=settings.learning_rate,
            device=settings.requested_device,
            shuffle=True,
            seed=settings.random_seed,
            cuda_fast_path=settings.cuda_fast_path,
        )

        if resume:
            if not config_path.is_file() or not state_path.is_file():
                raise FileNotFoundError(
                    "resume requires run_config.json and run_state.json"
                )
            stored_config = _read_json(config_path)
            if stored_config != expected_config:
                raise ValueError("resume configuration does not match run_config")
            config = stored_config
            state = _load_run_state(state_path)
            trainer_record = state.get("trainer_checkpoint")
            dataset_record = state.get("current_dataset")
            if not isinstance(trainer_record, Mapping) or not isinstance(
                dataset_record,
                Mapping,
            ):
                raise ValueError("run state is missing trainer or dataset artifact")
            trainer_path = _resolved_artifact_path(
                trainer_record,
                resolved_output,
            )
            current_dataset_path = _resolved_artifact_path(
                dataset_record,
                resolved_output,
            )
            trainer.load_state_dict(
                torch.load(
                    trainer_path,
                    map_location=trainer.device,
                    weights_only=True,
                )
            )
            (
                current_joint_angles,
                current_distances,
                current_sources,
                joint_limits,
            ) = _load_dataset(current_dataset_path)
        else:
            config = expected_config
            (
                current_joint_angles,
                current_distances,
                current_sources,
                joint_limits,
            ) = _load_dataset(dataset_path)
            if settings.number_of_new_samples > current_joint_angles.shape[0]:
                raise ValueError(
                    "number_of_new_samples cannot exceed dataset size"
                )
            _atomic_json_dump(config, config_path)
            state = _fresh_state(
                resolved_output,
                trainer,
                current_joint_angles,
                current_distances,
                current_sources,
                joint_limits,
            )
            _atomic_json_dump(state, state_path)

        if settings.number_of_new_samples > current_joint_angles.shape[0]:
            raise ValueError("number_of_new_samples cannot exceed dataset size")
        sampling_function = boundary_sampling_function
        if sampling_function is None:
            sampling_function = _default_boundary_sampler(
                settings,
                trainer.device,
            )
        if not callable(sampling_function):
            raise TypeError("boundary_sampling_function must be callable")
        labeling_function = ground_truth_batch_function
        if labeling_function is None:
            labeling_function = _default_ground_truth_function(
                selected_urdf_path,
                settings,
            )
        if not callable(labeling_function):
            raise TypeError("ground_truth_batch_function must be callable")

        while state["phase"] != ACTIVE_PHASE_COMPLETE:
            round_index = int(state["round_index"])
            if not 1 <= round_index <= settings.active_rounds:
                raise ValueError("run_state round_index is outside active rounds")
            paths = _round_paths(resolved_output, round_index)
            phase_artifacts = state.get("phase_artifacts")
            if not isinstance(phase_artifacts, dict):
                raise TypeError("phase_artifacts must be an object")

            if state["phase"] == ACTIVE_PHASE_READY:
                training_start = perf_counter()
                history = trainer.train_round(
                    current_joint_angles,
                    current_distances,
                    epochs=settings.epochs_per_round,
                    on_epoch_end=on_epoch_end,
                )
                training_seconds = perf_counter() - training_start
                _atomic_torch_save(trainer.state_dict(), paths["trainer"])
                state["trainer_checkpoint"] = _artifact_record(
                    paths["trainer"],
                    resolved_output,
                )
                state["phase_artifacts"] = {
                    "training": {
                        "seconds": training_seconds,
                        "start_epoch": history.start_epoch,
                        "end_epoch": history.end_epoch,
                        "optimizer_steps": history.optimizer_step_count,
                        "final_loss": history.training_losses[-1],
                    }
                }
                state["phase"] = ACTIVE_PHASE_TRAINED
                _atomic_json_dump(state, state_path)
                phase_artifacts = state["phase_artifacts"]

            if state["phase"] == ACTIVE_PHASE_TRAINED:
                sampling_start = perf_counter()
                sampling_seed = settings.random_seed + round_index - 1
                sampled_angles = np.asarray(
                    sampling_function(
                        trainer.model,
                        joint_limits,
                        settings.number_of_new_samples,
                        sampling_seed,
                    ),
                    dtype=float,
                )
                sampling_seconds = perf_counter() - sampling_start
                if sampled_angles.shape != (
                    settings.number_of_new_samples,
                    PANDA_ARM_DOF,
                ):
                    raise ValueError(
                        "boundary sampler must return shape "
                        "(number_of_new_samples, 7)"
                    )
                if not np.all(np.isfinite(sampled_angles)):
                    raise ValueError("boundary samples must be finite")
                if np.any(sampled_angles < joint_limits[:, 0]) or np.any(
                    sampled_angles > joint_limits[:, 1]
                ):
                    raise ValueError("boundary samples must stay inside limits")
                _atomic_npz_save(
                    paths["samples"],
                    joint_angles=sampled_angles,
                )
                phase_artifacts["sampling"] = {
                    "seconds": sampling_seconds,
                    "seed": sampling_seed,
                    "artifact": _artifact_record(
                        paths["samples"],
                        resolved_output,
                    ),
                }
                state["phase"] = ACTIVE_PHASE_SAMPLED
                _atomic_json_dump(state, state_path)

            if state["phase"] == ACTIVE_PHASE_SAMPLED:
                sample_record = phase_artifacts["sampling"]["artifact"]
                sample_path = _resolved_artifact_path(
                    sample_record,
                    resolved_output,
                )
                with np.load(sample_path, allow_pickle=False) as samples:
                    sampled_angles = np.asarray(
                        samples["joint_angles"],
                        dtype=float,
                    )
                labeling_start = perf_counter()
                labeled_distances_raw, labeled_sources_raw = labeling_function(
                    sampled_angles
                )
                labeling_seconds = perf_counter() - labeling_start
                labeled_distances = np.asarray(
                    labeled_distances_raw,
                    dtype=float,
                )
                labeled_sources = np.asarray(labeled_sources_raw)
                _validated_dataset_arrays(
                    sampled_angles,
                    labeled_distances,
                    labeled_sources,
                    joint_limits,
                )
                labeled_sources = labeled_sources.astype(
                    PANDA_NEAREST_SOURCE_DTYPE,
                    copy=False,
                )
                _atomic_npz_save(
                    paths["labels"],
                    joint_angles=sampled_angles,
                    distances=labeled_distances,
                    nearest_sources=labeled_sources,
                )
                phase_artifacts["labeling"] = {
                    "seconds": labeling_seconds,
                    "artifact": _artifact_record(
                        paths["labels"],
                        resolved_output,
                    ),
                }
                state["phase"] = ACTIVE_PHASE_LABELED
                _atomic_json_dump(state, state_path)

            if state["phase"] == ACTIVE_PHASE_LABELED:
                label_record = phase_artifacts["labeling"]["artifact"]
                label_path = _resolved_artifact_path(
                    label_record,
                    resolved_output,
                )
                with np.load(label_path, allow_pickle=False) as labels:
                    sampled_angles = np.asarray(labels["joint_angles"], dtype=float)
                    labeled_distances = np.asarray(labels["distances"], dtype=float)
                    labeled_sources = np.asarray(labels["nearest_sources"])
                replacement_seed = (
                    settings.random_seed + settings.active_rounds + round_index - 1
                )
                replacement = replace_panda_active_dataset_samples(
                    joint_angles=current_joint_angles,
                    distances=current_distances,
                    nearest_sources=current_sources,
                    new_joint_angles=sampled_angles,
                    new_distances=labeled_distances,
                    new_nearest_sources=labeled_sources,
                    joint_limits=joint_limits,
                    replacement_seed=replacement_seed,
                )
                _atomic_npz_save(
                    paths["update"],
                    removed_indices=replacement.removed_indices,
                    new_joint_angles=sampled_angles,
                    new_distances=labeled_distances,
                    new_nearest_sources=labeled_sources,
                )
                new_dataset_path = (
                    resolved_output
                    / "state"
                    / f"dataset_round_{round_index:03d}.npz"
                )
                _save_dataset(
                    new_dataset_path,
                    replacement.updated_joint_angles,
                    replacement.updated_distances,
                    replacement.updated_nearest_sources,
                    joint_limits,
                )
                phase_artifacts["replacement"] = {
                    "seconds": replacement.replacement_seconds,
                    "seed": replacement_seed,
                    "artifact": _artifact_record(
                        paths["update"],
                        resolved_output,
                    ),
                }
                round_summary = {
                    "round_index": round_index,
                    "training": phase_artifacts["training"],
                    "dataset": {
                        "sample_count": int(
                            replacement.updated_joint_angles.shape[0]
                        ),
                        "new_sample_count": int(sampled_angles.shape[0]),
                        "state_snapshot_retention": (
                            DATASET_STATE_RETENTION_POLICY
                        ),
                        "near_sample_count": int(
                            np.sum(
                                np.abs(
                                    replacement.updated_distances[:, 0]
                                )
                                <= DEFAULT_NEAR_DISTANCE
                            )
                        ),
                    },
                    "timings_seconds": {
                        "training": phase_artifacts["training"]["seconds"],
                        "sampling": phase_artifacts["sampling"]["seconds"],
                        "labeling": phase_artifacts["labeling"]["seconds"],
                        "replacement": replacement.replacement_seconds,
                    },
                    "artifacts": {
                        "trainer": state["trainer_checkpoint"],
                        "samples": phase_artifacts["sampling"]["artifact"],
                        "labels": phase_artifacts["labeling"]["artifact"],
                        "update": phase_artifacts["replacement"]["artifact"],
                    },
                }
                _atomic_json_dump(round_summary, paths["summary"])
                previous_dataset_record = state["current_dataset"]
                state["current_dataset"] = _artifact_record(
                    new_dataset_path,
                    resolved_output,
                )
                state["completed_rounds"] = round_index
                state["round_index"] = round_index + 1
                state["phase_artifacts"] = {}
                state["phase"] = (
                    ACTIVE_PHASE_COMPLETE
                    if round_index == settings.active_rounds
                    else ACTIVE_PHASE_READY
                )
                _atomic_json_dump(state, state_path)
                current_joint_angles = replacement.updated_joint_angles
                current_distances = replacement.updated_distances
                current_sources = replacement.updated_nearest_sources
                if isinstance(previous_dataset_record, Mapping):
                    previous_dataset_path = (
                        resolved_output / str(previous_dataset_record["path"])
                    ).resolve()
                    if previous_dataset_path != dataset_path:
                        previous_dataset_path.unlink(missing_ok=True)

        invocation_elapsed_seconds = perf_counter() - start_time
        return _finalize_run(
            resolved_output,
            trainer,
            config,
            current_joint_angles,
            current_distances,
            current_sources,
            joint_limits,
            invocation_elapsed_seconds,
            checkpoint_filename,
            checkpoint_metadata,
            model_name,
        )


def run_panda_joint_nn_active_training(
    *,
    training_dataset_path: str | Path,
    output_directory: str | Path,
    urdf_path: str | Path = DEFAULT_PANDA_URDF_PATH,
    settings: PandaActiveTrainingSettings | None = None,
    resume: bool = False,
    on_epoch_end: GlobalEpochEndCallback | None = None,
    boundary_sampling_function: BoundarySamplingFunction | None = None,
    ground_truth_batch_function: PandaGroundTruthBatchFunction | None = None,
) -> PandaActiveTrainingRun:
    """기존 JointNN active baseline을 같은 저장 계약으로 실행한다."""
    return _run_panda_active_training(
        training_dataset_path=training_dataset_path,
        output_directory=output_directory,
        urdf_path=urdf_path,
        settings=settings,
        resume=resume,
        on_epoch_end=on_epoch_end,
        boundary_sampling_function=boundary_sampling_function,
        ground_truth_batch_function=ground_truth_batch_function,
        model_factory=lambda: JointNN(
            input_dimension=PANDA_ARM_DOF,
            hidden_dimensions=DEFAULT_HIDDEN_DIMENSIONS,
        ),
        model_config={
            "name": "JointNN",
            "input_dimension": PANDA_ARM_DOF,
            "hidden_dimensions": list(DEFAULT_HIDDEN_DIMENSIONS),
        },
        checkpoint_filename=JOINT_CHECKPOINT_FILENAME,
        checkpoint_metadata={"input_dimension": PANDA_ARM_DOF},
        model_name="JointNN",
    )


def run_panda_se3_nn_active_training(
    *,
    training_dataset_path: str | Path,
    output_directory: str | Path,
    urdf_path: str | Path = DEFAULT_PANDA_URDF_PATH,
    settings: PandaActiveTrainingSettings | None = None,
    resume: bool = False,
    on_epoch_end: GlobalEpochEndCallback | None = None,
    boundary_sampling_function: BoundarySamplingFunction | None = None,
    ground_truth_batch_function: PandaGroundTruthBatchFunction | None = None,
) -> PandaActiveTrainingRun:
    """같은 Panda active 조건으로 SE3NN 표현 모델을 실행한다."""
    return _run_panda_active_training(
        training_dataset_path=training_dataset_path,
        output_directory=output_directory,
        urdf_path=urdf_path,
        settings=settings,
        resume=resume,
        on_epoch_end=on_epoch_end,
        boundary_sampling_function=boundary_sampling_function,
        ground_truth_batch_function=ground_truth_batch_function,
        model_factory=lambda: SE3NN(
            hidden_dimensions=DEFAULT_HIDDEN_DIMENSIONS,
        ),
        model_config={
            "name": "SE3NN",
            "joint_input_dimension": PANDA_ARM_DOF,
            "feature_dimension": PANDA_SE3_FEATURE_DIMENSION,
            "hidden_dimensions": list(DEFAULT_HIDDEN_DIMENSIONS),
        },
        checkpoint_filename=SE3_CHECKPOINT_FILENAME,
        checkpoint_metadata={
            "model_name": "SE3NN",
            "joint_input_dimension": PANDA_ARM_DOF,
            "feature_dimension": PANDA_SE3_FEATURE_DIMENSION,
        },
        model_name="SE3NN",
    )


def _build_argument_parser() -> argparse.ArgumentParser:
    """Panda JointNN 및 SE3NN active CLI 인자를 정의한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=SUPPORTED_MODELS,
        default="joint",
        help="train the joint-angle baseline or the SE(3) representation model",
    )
    parser.add_argument(
        "--training-dataset",
        type=Path,
        default=DEFAULT_TRAINING_DATASET_PATH,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="defaults to a model-specific output directory",
    )
    parser.add_argument(
        "--urdf",
        type=Path,
        default=DEFAULT_PANDA_URDF_PATH,
    )
    parser.add_argument("--active-rounds", type=int, default=DEFAULT_ACTIVE_ROUNDS)
    parser.add_argument(
        "--epochs-per-round",
        type=int,
        default=DEFAULT_EPOCHS_PER_ROUND,
    )
    parser.add_argument(
        "--new-samples",
        type=int,
        default=DEFAULT_PANDA_ACTIVE_SAMPLE_COUNT,
    )
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--sigma-e", type=float, default=DEFAULT_BOUNDARY_SCALE)
    parser.add_argument(
        "--proposal-scale",
        type=float,
        default=DEFAULT_PROPOSAL_SCALE,
    )
    parser.add_argument(
        "--minimum-uniform-value",
        type=float,
        default=DEFAULT_MINIMUM_UNIFORM_VALUE,
    )
    parser.add_argument(
        "--mcmc-steps",
        type=int,
        default=DEFAULT_MAXIMUM_STEPS,
    )
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_SEED)
    parser.add_argument(
        "--device",
        choices=SUPPORTED_DEVICES,
        default="cuda",
    )
    parser.add_argument(
        "--cuda-fast-path",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--log-every", type=int, default=DEFAULT_LOG_EVERY)
    parser.add_argument("--resume", action="store_true")
    return parser


def main() -> None:
    """CLI 설정으로 선택한 Panda active 모델을 실행한다."""
    arguments = _build_argument_parser().parse_args()
    settings = PandaActiveTrainingSettings(
        active_rounds=arguments.active_rounds,
        epochs_per_round=arguments.epochs_per_round,
        number_of_new_samples=arguments.new_samples,
        batch_size=arguments.batch_size,
        learning_rate=arguments.learning_rate,
        sigma_e=arguments.sigma_e,
        proposal_scale=arguments.proposal_scale,
        minimum_uniform_value=arguments.minimum_uniform_value,
        maximum_mcmc_steps=arguments.mcmc_steps,
        number_of_workers=arguments.workers,
        random_seed=arguments.seed,
        requested_device=arguments.device,
        cuda_fast_path=arguments.cuda_fast_path,
        log_every=arguments.log_every,
    )
    total_epochs = settings.active_rounds * settings.epochs_per_round
    callback = make_active_progress_callback(
        total_epochs=total_epochs,
        log_every=settings.log_every,
    )
    output_directory = arguments.output_dir
    if output_directory is None:
        output_directory = (
            DEFAULT_OUTPUT_DIRECTORY
            if arguments.model == "joint"
            else DEFAULT_SE3_OUTPUT_DIRECTORY
        )
    training_runner = (
        run_panda_joint_nn_active_training
        if arguments.model == "joint"
        else run_panda_se3_nn_active_training
    )
    print(f"model: {arguments.model}", flush=True)
    print(f"training dataset: {arguments.training_dataset}", flush=True)
    print(f"output directory: {output_directory}", flush=True)
    print(f"Panda URDF: {arguments.urdf}", flush=True)
    print(f"device: {settings.requested_device}", flush=True)
    print(f"CPU workers: {settings.number_of_workers}", flush=True)
    print(f"resume: {arguments.resume}", flush=True)
    result = training_runner(
        training_dataset_path=arguments.training_dataset,
        output_directory=output_directory,
        urdf_path=arguments.urdf,
        settings=settings,
        resume=arguments.resume,
        on_epoch_end=callback,
    )
    print(f"completed epochs: {result.summary['training']['completed_epochs']}")
    print(f"optimizer steps: {result.summary['training']['optimizer_step_count']}")
    print(f"checkpoint: {result.checkpoint_path}")
    print(f"final dataset: {result.final_dataset_path}")
    print(f"summary: {result.summary_path}")
    print(f"loss curve: {result.loss_curve_path}")


if __name__ == "__main__":
    main()
