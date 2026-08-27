"""Panda 고정 uniform 데이터로 JointNN 또는 SE3NN none을 학습한다."""

import argparse
import hashlib
import json
import math
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from snu_alcd.models.joint_nn import DEFAULT_HIDDEN_DIMENSIONS, JointNN
from snu_alcd.models.se3_nn import PANDA_SE3_FEATURE_DIMENSION, SE3NN
from snu_alcd.training.fixed_dataset import (
    train_cuda_resident_fixed_dataset_model,
    train_fixed_dataset_model,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TRAINING_DATASET_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "stage9_3_panda_uniform_hybrid_train_n1000000_w8_seed0"
    / "uniform_dataset.npz"
)
DEFAULT_OUTPUT_DIRECTORY = (
    PROJECT_ROOT / "outputs" / "stage9_4_panda_joint_nn_none"
)
DEFAULT_SE3_OUTPUT_DIRECTORY = (
    PROJECT_ROOT / "outputs" / "stage9_8_panda_se3_nn_none"
)
DEFAULT_EPOCHS = 20_000
DEFAULT_BATCH_SIZE = 10_000
DEFAULT_LEARNING_RATE = 5e-4
DEFAULT_RANDOM_SEED = 0
DEFAULT_LOG_EVERY = 10
PANDA_INPUT_DIMENSION = 7
CHECKPOINT_FILENAME = "joint_nn_none.pt"
SE3_CHECKPOINT_FILENAME = "se3_nn_none.pt"
SUMMARY_FILENAME = "training_summary.json"
LOSS_CURVE_FILENAME = "loss_curve.png"
SUPPORTED_MODELS = ("joint", "se3")
SUPPORTED_DEVICE_REQUESTS = ("auto", "cuda", "mps", "cpu")
SUPPORTED_FLOAT32_MATMUL_PRECISIONS = ("highest", "high")
STANDARD_TRAINING_BACKEND = "dataloader"
CUDA_FAST_TRAINING_BACKEND = "cuda_resident_fused_compile"


@dataclass(frozen=True)
class PandaJointNNTrainingSettings:
    """Panda JointNN 및 SE3NN none 비교의 고정 학습 설정."""

    epochs: int = DEFAULT_EPOCHS
    batch_size: int = DEFAULT_BATCH_SIZE
    learning_rate: float = DEFAULT_LEARNING_RATE
    random_seed: int = DEFAULT_RANDOM_SEED
    requested_device: str = "auto"
    log_every: int = DEFAULT_LOG_EVERY
    cuda_fast_path: bool = False
    float32_matmul_precision: str = "highest"

    def __post_init__(self) -> None:
        """학습을 시작하기 전에 CLI 설정값을 검증한다."""
        positive_integer_names = ("epochs", "batch_size", "log_every")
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

        learning_rate = float(self.learning_rate)
        if not math.isfinite(learning_rate) or learning_rate <= 0.0:
            raise ValueError("learning_rate must be a positive finite value")
        if self.requested_device not in SUPPORTED_DEVICE_REQUESTS:
            raise ValueError(
                "requested_device must be one of "
                f"{SUPPORTED_DEVICE_REQUESTS}"
            )
        if not isinstance(self.cuda_fast_path, bool):
            raise TypeError("cuda_fast_path must be a bool")
        if (
            self.float32_matmul_precision
            not in SUPPORTED_FLOAT32_MATMUL_PRECISIONS
        ):
            raise ValueError(
                "float32_matmul_precision must be one of "
                f"{SUPPORTED_FLOAT32_MATMUL_PRECISIONS}"
            )


@dataclass(frozen=True)
class PandaJointNNTrainingRun:
    """완료된 Panda none 학습의 모델, 기록, 요약과 결과 경로."""

    model: nn.Module
    training_losses: list[float]
    summary: dict[str, object]
    checkpoint_path: Path
    summary_path: Path
    loss_curve_path: Path


def _output_paths(
    output_directory: Path,
    *,
    checkpoint_filename: str = CHECKPOINT_FILENAME,
) -> tuple[Path, Path, Path]:
    """한 학습 run이 만드는 세 결과 경로를 반환한다."""
    return (
        output_directory / checkpoint_filename,
        output_directory / SUMMARY_FILENAME,
        output_directory / LOSS_CURVE_FILENAME,
    )


def _check_output_targets(
    output_directory: str | Path,
    *,
    overwrite: bool,
    checkpoint_filename: str = CHECKPOINT_FILENAME,
) -> tuple[Path, Path, Path, Path]:
    """출력 위치를 해석하고 기존 결과의 비의도적 덮어쓰기를 막는다."""
    if not isinstance(overwrite, bool):
        raise TypeError("overwrite must be a bool")

    resolved_output_directory = Path(output_directory).expanduser().resolve()
    checkpoint_path, summary_path, loss_curve_path = _output_paths(
        resolved_output_directory,
        checkpoint_filename=checkpoint_filename,
    )
    existing_paths = [
        path
        for path in (checkpoint_path, summary_path, loss_curve_path)
        if path.exists()
    ]
    if existing_paths and not overwrite:
        existing_names = ", ".join(path.name for path in existing_paths)
        raise FileExistsError(
            "refusing to overwrite existing output files without "
            f"--overwrite: {existing_names}"
        )

    return (
        resolved_output_directory,
        checkpoint_path,
        summary_path,
        loss_curve_path,
    )


def _sha256_file(path: Path) -> str:
    """학습 데이터 파일의 재현성 식별용 SHA-256을 계산한다."""
    with path.open("rb") as input_file:
        return hashlib.file_digest(input_file, "sha256").hexdigest()


def _load_training_dataset(
    training_dataset_path: str | Path,
) -> tuple[Path, NDArray[np.float64], NDArray[np.float64]]:
    """NPZ에서 Panda 관절각과 signed distance 학습 정답만 읽는다."""
    resolved_path = Path(training_dataset_path).expanduser().resolve()
    if not resolved_path.is_file():
        raise FileNotFoundError(
            f"training dataset does not exist: {resolved_path}"
        )

    with np.load(resolved_path, allow_pickle=False) as dataset:
        required_keys = {"joint_angles", "distances"}
        missing_keys = required_keys.difference(dataset.files)
        if missing_keys:
            missing_names = ", ".join(sorted(missing_keys))
            raise ValueError(
                f"training dataset is missing required arrays: {missing_names}"
            )
        joint_angles = np.asarray(dataset["joint_angles"])
        distances = np.asarray(dataset["distances"])

    if joint_angles.ndim != 2 or joint_angles.shape[1] != PANDA_INPUT_DIMENSION:
        raise ValueError(
            "joint_angles must have shape (number_of_samples, 7)"
        )
    if distances.ndim != 2 or distances.shape != (joint_angles.shape[0], 1):
        raise ValueError(
            "distances must have shape (number_of_samples, 1) and match "
            "joint_angles rows"
        )
    if joint_angles.shape[0] == 0:
        raise ValueError("training dataset must contain at least one sample")

    return resolved_path, joint_angles, distances


def select_training_device(requested_device: str) -> torch.device:
    """명시된 장치를 검증하거나 CUDA, MPS, CPU 순서로 자동 선택한다."""
    if requested_device not in SUPPORTED_DEVICE_REQUESTS:
        raise ValueError(
            "requested_device must be one of "
            f"{SUPPORTED_DEVICE_REQUESTS}"
        )
    if requested_device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if requested_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if requested_device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is not available")

    return torch.device(requested_device)


def _device_name(device: torch.device) -> str:
    """요약 파일에 기록할 실제 연산 장치 이름을 반환한다."""
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    if device.type == "mps":
        return "Apple Metal Performance Shaders"
    return "CPU"


def select_training_backend(
    *,
    cuda_fast_path: bool,
    device: torch.device,
) -> str:
    """요청 설정과 실제 장치로 일반 또는 CUDA fast backend를 선택한다."""
    if not isinstance(cuda_fast_path, bool):
        raise TypeError("cuda_fast_path must be a bool")
    if cuda_fast_path:
        if device.type != "cuda":
            raise RuntimeError("CUDA fast path requires a CUDA device")
        return CUDA_FAST_TRAINING_BACKEND
    return STANDARD_TRAINING_BACKEND


def make_progress_callback(
    *,
    total_epochs: int,
    log_every: int,
) -> Callable[[int, float], None]:
    """tmux에서 즉시 확인 가능한 epoch 진행 로그 callback을 만든다."""
    start_time = perf_counter()

    def print_progress(epoch: int, training_loss: float) -> None:
        if epoch == 1 or epoch % log_every == 0 or epoch == total_epochs:
            elapsed_seconds = perf_counter() - start_time
            print(
                f"epoch {epoch}/{total_epochs} | "
                f"loss={training_loss:.10f} | "
                f"elapsed={elapsed_seconds:.1f}s",
                flush=True,
            )

    return print_progress


def _save_loss_curve(
    training_losses: Sequence[float],
    path: Path,
    *,
    model_name: str = "JointNN",
) -> None:
    """epoch별 optimization-time training MSE를 PNG로 저장한다."""
    figure, axis = plt.subplots(figsize=(8.0, 4.8))
    epochs = np.arange(1, len(training_losses) + 1)
    axis.plot(epochs, training_losses, color="tab:blue", linewidth=1.5)
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Optimization-time training MSE")
    axis.set_title(f"Panda {model_name} None Training Loss")
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def _run_panda_none_training(
    *,
    training_dataset_path: str | Path,
    output_directory: str | Path,
    model_factory: Callable[[], nn.Module],
    model_summary: dict[str, object],
    checkpoint_metadata: dict[str, object],
    checkpoint_filename: str,
    model_name: str,
    settings: PandaJointNNTrainingSettings | None = None,
    overwrite: bool = False,
    on_epoch_end: Callable[[int, float], None] | None = None,
) -> PandaJointNNTrainingRun:
    """고정 Panda 데이터를 지정한 none 모델로 학습하고 결과를 저장한다."""
    if settings is None:
        settings = PandaJointNNTrainingSettings()
    elif not isinstance(settings, PandaJointNNTrainingSettings):
        raise TypeError("settings must be a PandaJointNNTrainingSettings")
    (
        resolved_output_directory,
        checkpoint_path,
        summary_path,
        loss_curve_path,
    ) = _check_output_targets(
        output_directory,
        overwrite=overwrite,
        checkpoint_filename=checkpoint_filename,
    )
    training_device = select_training_device(settings.requested_device)
    training_backend = select_training_backend(
        cuda_fast_path=settings.cuda_fast_path,
        device=training_device,
    )
    resolved_dataset_path, joint_angles, distances = _load_training_dataset(
        training_dataset_path
    )
    dataset_sha256 = _sha256_file(resolved_dataset_path)

    torch.manual_seed(settings.random_seed)
    if training_device.type == "cuda":
        torch.cuda.manual_seed_all(settings.random_seed)
    model = model_factory()
    parameter_count = sum(parameter.numel() for parameter in model.parameters())

    previous_float32_matmul_precision = torch.get_float32_matmul_precision()
    if training_device.type == "cuda":
        torch.set_float32_matmul_precision(
            settings.float32_matmul_precision
        )
    try:
        start_time = perf_counter()
        training_function = train_fixed_dataset_model
        if settings.cuda_fast_path:
            training_function = train_cuda_resident_fixed_dataset_model
        history = training_function(
            model,
            joint_angles,
            distances,
            epochs=settings.epochs,
            batch_size=settings.batch_size,
            learning_rate=settings.learning_rate,
            device=training_device,
            shuffle=True,
            seed=settings.random_seed,
            on_epoch_end=on_epoch_end,
        )
        elapsed_seconds = perf_counter() - start_time
    finally:
        torch.set_float32_matmul_precision(
            previous_float32_matmul_precision
        )

    model.to("cpu")
    summary: dict[str, object] = {
        "training_dataset": {
            "path": str(resolved_dataset_path),
            "sha256": dataset_sha256,
            "sample_count": int(joint_angles.shape[0]),
            "joint_angles_shape": list(joint_angles.shape),
            "distances_shape": list(distances.shape),
        },
        "model": {
            **model_summary,
            "parameter_count": parameter_count,
        },
        "training": {
            **asdict(settings),
            "optimizer": "Adam",
            "loss": "MSE",
            "optimizer_step_count": history.optimizer_step_count,
            "training_losses": history.training_losses,
            "final_training_loss": history.training_losses[-1],
        },
        "execution": {
            "selected_device": str(training_device),
            "device_name": _device_name(training_device),
            "torch_version": torch.__version__,
            "elapsed_seconds": elapsed_seconds,
            "training_backend": training_backend,
            "cuda_fast_path": settings.cuda_fast_path,
            "gpu_resident_dataset": settings.cuda_fast_path,
            "fused_adam": settings.cuda_fast_path,
            "torch_compile": settings.cuda_fast_path,
            "float32_matmul_precision": (
                settings.float32_matmul_precision
                if training_device.type == "cuda"
                else previous_float32_matmul_precision
            ),
        },
    }

    resolved_output_directory.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            **checkpoint_metadata,
            "model_state_dict": model.state_dict(),
            "hidden_dimensions": DEFAULT_HIDDEN_DIMENSIONS,
            "training_settings": asdict(settings),
            "training_dataset_path": str(resolved_dataset_path),
            "training_dataset_sha256": dataset_sha256,
            "optimizer_step_count": history.optimizer_step_count,
            "final_training_loss": history.training_losses[-1],
        },
        checkpoint_path,
    )
    with summary_path.open("w", encoding="utf-8") as summary_file:
        json.dump(summary, summary_file, indent=2, sort_keys=True)
        summary_file.write("\n")
    _save_loss_curve(
        history.training_losses,
        loss_curve_path,
        model_name=model_name,
    )

    return PandaJointNNTrainingRun(
        model=model,
        training_losses=history.training_losses,
        summary=summary,
        checkpoint_path=checkpoint_path,
        summary_path=summary_path,
        loss_curve_path=loss_curve_path,
    )


def run_panda_joint_nn_training(
    *,
    training_dataset_path: str | Path,
    output_directory: str | Path,
    settings: PandaJointNNTrainingSettings | None = None,
    overwrite: bool = False,
    on_epoch_end: Callable[[int, float], None] | None = None,
) -> PandaJointNNTrainingRun:
    """고정 Panda 데이터로 기존 JointNN none baseline을 학습한다."""
    return _run_panda_none_training(
        training_dataset_path=training_dataset_path,
        output_directory=output_directory,
        model_factory=lambda: JointNN(
            input_dimension=PANDA_INPUT_DIMENSION,
            hidden_dimensions=DEFAULT_HIDDEN_DIMENSIONS,
        ),
        model_summary={
            "name": "JointNN",
            "input_dimension": PANDA_INPUT_DIMENSION,
            "hidden_dimensions": list(DEFAULT_HIDDEN_DIMENSIONS),
        },
        checkpoint_metadata={"input_dimension": PANDA_INPUT_DIMENSION},
        checkpoint_filename=CHECKPOINT_FILENAME,
        model_name="JointNN",
        settings=settings,
        overwrite=overwrite,
        on_epoch_end=on_epoch_end,
    )


def run_panda_se3_nn_training(
    *,
    training_dataset_path: str | Path,
    output_directory: str | Path,
    settings: PandaJointNNTrainingSettings | None = None,
    overwrite: bool = False,
    on_epoch_end: Callable[[int, float], None] | None = None,
) -> PandaJointNNTrainingRun:
    """같은 고정 Panda 데이터와 조건으로 SE3NN none을 학습한다."""
    return _run_panda_none_training(
        training_dataset_path=training_dataset_path,
        output_directory=output_directory,
        model_factory=lambda: SE3NN(
            hidden_dimensions=DEFAULT_HIDDEN_DIMENSIONS,
        ),
        model_summary={
            "name": "SE3NN",
            "joint_input_dimension": PANDA_INPUT_DIMENSION,
            "feature_dimension": PANDA_SE3_FEATURE_DIMENSION,
            "hidden_dimensions": list(DEFAULT_HIDDEN_DIMENSIONS),
        },
        checkpoint_metadata={
            "model_name": "SE3NN",
            "joint_input_dimension": PANDA_INPUT_DIMENSION,
            "feature_dimension": PANDA_SE3_FEATURE_DIMENSION,
        },
        checkpoint_filename=SE3_CHECKPOINT_FILENAME,
        model_name="SE3NN",
        settings=settings,
        overwrite=overwrite,
        on_epoch_end=on_epoch_end,
    )


def _build_argument_parser() -> argparse.ArgumentParser:
    """Panda JointNN 및 SE3NN none 학습 CLI 인자를 정의한다."""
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
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=DEFAULT_LEARNING_RATE,
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_SEED)
    parser.add_argument(
        "--device",
        choices=SUPPORTED_DEVICE_REQUESTS,
        default="auto",
    )
    parser.add_argument("--log-every", type=int, default=DEFAULT_LOG_EVERY)
    parser.add_argument(
        "--cuda-fast-path",
        action="store_true",
        help=(
            "keep the full dataset on CUDA and use fused Adam with "
            "torch.compile"
        ),
    )
    parser.add_argument(
        "--float32-matmul-precision",
        choices=SUPPORTED_FLOAT32_MATMUL_PRECISIONS,
        default="highest",
        help="use 'high' to allow TF32 acceleration on supported CUDA GPUs",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    """CLI 설정으로 선택한 Panda none 모델 학습을 실행한다."""
    arguments = _build_argument_parser().parse_args()
    output_directory = arguments.output_dir
    if output_directory is None:
        output_directory = (
            DEFAULT_OUTPUT_DIRECTORY
            if arguments.model == "joint"
            else DEFAULT_SE3_OUTPUT_DIRECTORY
        )
    settings = PandaJointNNTrainingSettings(
        epochs=arguments.epochs,
        batch_size=arguments.batch_size,
        learning_rate=arguments.learning_rate,
        random_seed=arguments.seed,
        requested_device=arguments.device,
        log_every=arguments.log_every,
        cuda_fast_path=arguments.cuda_fast_path,
        float32_matmul_precision=arguments.float32_matmul_precision,
    )
    progress_callback = make_progress_callback(
        total_epochs=settings.epochs,
        log_every=settings.log_every,
    )

    print(f"model: {arguments.model}", flush=True)
    print(f"training dataset: {arguments.training_dataset}", flush=True)
    print(f"output directory: {output_directory}", flush=True)
    print(f"requested device: {settings.requested_device}", flush=True)
    selected_device = select_training_device(settings.requested_device)
    training_backend = select_training_backend(
        cuda_fast_path=settings.cuda_fast_path,
        device=selected_device,
    )
    print(f"selected device: {selected_device}", flush=True)
    print(f"device name: {_device_name(selected_device)}", flush=True)
    print(f"training backend: {training_backend}", flush=True)
    print(
        "float32 matmul precision: "
        f"{settings.float32_matmul_precision}",
        flush=True,
    )
    training_runner = run_panda_joint_nn_training
    if arguments.model == "se3":
        training_runner = run_panda_se3_nn_training
    result = training_runner(
        training_dataset_path=arguments.training_dataset,
        output_directory=output_directory,
        settings=settings,
        overwrite=arguments.overwrite,
        on_epoch_end=progress_callback,
    )

    execution = result.summary["execution"]
    training = result.summary["training"]
    print(f"selected device: {execution['selected_device']}")
    print(f"device name: {execution['device_name']}")
    print(f"optimizer steps: {training['optimizer_step_count']}")
    print(f"final training loss: {training['final_training_loss']:.10f}")
    print(f"checkpoint: {result.checkpoint_path}")
    print(f"summary: {result.summary_path}")
    print(f"loss curve: {result.loss_curve_path}")


if __name__ == "__main__":
    main()
