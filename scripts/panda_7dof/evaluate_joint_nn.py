"""Panda JointNN 또는 SE3NN none을 고정 test dataset에서 평가한다."""

import argparse
import hashlib
import json
import math
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from snu_alcd.evaluation.collision_metrics import (
    DEFAULT_NEAR_BOUNDARY_DISTANCE,
    calculate_collision_classification_metrics,
)
from snu_alcd.evaluation.fixed_dataset import (
    calculate_distance_regression_metrics,
    predict_fixed_dataset_distances,
)
from snu_alcd.models.joint_nn import JointNN
from snu_alcd.models.se3_nn import PANDA_SE3_FEATURE_DIMENSION, SE3NN

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "stage9_4_panda_joint_nn_none"
    / "joint_nn_none.pt"
)
DEFAULT_TEST_DATASET_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "stage9_3_panda_uniform_hybrid_test_n1000000_w8_seed1"
    / "uniform_dataset.npz"
)
DEFAULT_OUTPUT_DIRECTORY = (
    PROJECT_ROOT / "outputs" / "stage9_5_panda_joint_nn_none_test"
)
DEFAULT_SE3_CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "stage9_8_panda_se3_nn_none"
    / "se3_nn_none.pt"
)
DEFAULT_SE3_OUTPUT_DIRECTORY = (
    PROJECT_ROOT / "outputs" / "stage9_9_panda_se3_nn_none_test"
)
DEFAULT_INFERENCE_BATCH_SIZE = 100_000
PANDA_INPUT_DIMENSION = 7
SUMMARY_FILENAME = "evaluation_summary.json"
PREDICTIONS_FILENAME = "predictions.npz"
SUPPORTED_MODELS = ("joint", "se3")
SUPPORTED_DEVICE_REQUESTS = ("auto", "cuda", "mps", "cpu")


@dataclass(frozen=True)
class PandaJointNNEvaluationSettings:
    """Panda JointNN 고정 test 평가 설정."""

    batch_size: int = DEFAULT_INFERENCE_BATCH_SIZE
    near_boundary_distance: float = DEFAULT_NEAR_BOUNDARY_DISTANCE
    requested_device: str = "auto"

    def __post_init__(self) -> None:
        if isinstance(self.batch_size, bool) or not isinstance(
            self.batch_size,
            int,
        ):
            raise TypeError("batch_size must be an integer")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        near_distance = float(self.near_boundary_distance)
        if not math.isfinite(near_distance) or near_distance <= 0.0:
            raise ValueError(
                "near_boundary_distance must be a positive finite value"
            )
        if self.requested_device not in SUPPORTED_DEVICE_REQUESTS:
            raise ValueError(
                "requested_device must be one of "
                f"{SUPPORTED_DEVICE_REQUESTS}"
            )


@dataclass(frozen=True)
class PandaJointNNEvaluationRun:
    """완료된 평가 요약, 예측과 저장 경로."""

    predicted_distances: NDArray[np.float32]
    summary: dict[str, object]
    summary_path: Path
    predictions_path: Path


def _sha256_file(path: Path) -> str:
    """입력·출력 artifact의 SHA-256을 계산한다."""
    with path.open("rb") as input_file:
        return hashlib.file_digest(input_file, "sha256").hexdigest()


def _output_paths(output_directory: Path) -> tuple[Path, Path]:
    """평가 JSON과 예측 NPZ 경로를 반환한다."""
    return (
        output_directory / SUMMARY_FILENAME,
        output_directory / PREDICTIONS_FILENAME,
    )


def _check_output_targets(
    output_directory: str | Path,
    *,
    overwrite: bool,
) -> tuple[Path, Path, Path]:
    """평가 출력 경로를 해석하고 비의도적 덮어쓰기를 막는다."""
    if not isinstance(overwrite, bool):
        raise TypeError("overwrite must be a bool")
    resolved_output_directory = Path(output_directory).expanduser().resolve()
    summary_path, predictions_path = _output_paths(resolved_output_directory)
    existing_paths = [
        path for path in (summary_path, predictions_path) if path.exists()
    ]
    if existing_paths and not overwrite:
        existing_names = ", ".join(path.name for path in existing_paths)
        raise FileExistsError(
            "refusing to overwrite existing output files without "
            f"--overwrite: {existing_names}"
        )
    return resolved_output_directory, summary_path, predictions_path


def _load_test_dataset(
    test_dataset_path: str | Path,
) -> tuple[Path, NDArray[np.float64], NDArray[np.float64]]:
    """Panda test NPZ의 관절각과 GT 거리를 검증해 읽는다."""
    resolved_path = Path(test_dataset_path).expanduser().resolve()
    if not resolved_path.is_file():
        raise FileNotFoundError(f"test dataset does not exist: {resolved_path}")
    with np.load(resolved_path, allow_pickle=False) as dataset:
        required_keys = {"joint_angles", "distances"}
        missing_keys = required_keys.difference(dataset.files)
        if missing_keys:
            missing_names = ", ".join(sorted(missing_keys))
            raise ValueError(
                f"test dataset is missing required arrays: {missing_names}"
            )
        joint_angles = np.asarray(dataset["joint_angles"])
        distances = np.asarray(dataset["distances"])

    if joint_angles.ndim != 2 or joint_angles.shape[1] != PANDA_INPUT_DIMENSION:
        raise ValueError(
            "joint_angles must have shape (number_of_samples, 7)"
        )
    if distances.shape != (joint_angles.shape[0], 1):
        raise ValueError(
            "distances must have shape (number_of_samples, 1) and match "
            "joint_angles rows"
        )
    if joint_angles.shape[0] == 0:
        raise ValueError("test dataset must contain at least one sample")
    if not np.all(np.isfinite(joint_angles)):
        raise ValueError("joint_angles must contain only finite values")
    if not np.all(np.isfinite(distances)):
        raise ValueError("distances must contain only finite values")
    return resolved_path, joint_angles, distances


def _load_model_checkpoint(
    checkpoint_path: str | Path,
) -> tuple[Path, nn.Module, tuple[int, ...]]:
    """일반 JointNN checkpoint를 CPU model로 엄격하게 복원한다."""
    resolved_path = Path(checkpoint_path).expanduser().resolve()
    if not resolved_path.is_file():
        raise FileNotFoundError(f"checkpoint does not exist: {resolved_path}")
    checkpoint = torch.load(resolved_path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError("checkpoint must contain a dictionary")
    required_keys = {
        "model_state_dict",
        "input_dimension",
        "hidden_dimensions",
    }
    missing_keys = required_keys.difference(checkpoint)
    if missing_keys:
        missing_names = ", ".join(sorted(missing_keys))
        raise ValueError(f"checkpoint is missing required entries: {missing_names}")

    input_dimension = checkpoint["input_dimension"]
    if input_dimension != PANDA_INPUT_DIMENSION:
        raise ValueError("checkpoint input_dimension must be 7")
    try:
        hidden_dimensions = tuple(int(value) for value in checkpoint["hidden_dimensions"])
    except (TypeError, ValueError) as error:
        raise ValueError("checkpoint hidden_dimensions must be a sequence") from error
    model = JointNN(
        input_dimension=PANDA_INPUT_DIMENSION,
        hidden_dimensions=hidden_dimensions,
    )
    try:
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    except (RuntimeError, TypeError) as error:
        raise ValueError("checkpoint model_state_dict is incompatible") from error
    return resolved_path, model, hidden_dimensions


def _load_se3_model_checkpoint(
    checkpoint_path: str | Path,
) -> tuple[Path, nn.Module, tuple[int, ...]]:
    """SE3NN checkpoint를 메타데이터까지 검증해 CPU model로 복원한다."""
    resolved_path = Path(checkpoint_path).expanduser().resolve()
    if not resolved_path.is_file():
        raise FileNotFoundError(f"checkpoint does not exist: {resolved_path}")
    checkpoint = torch.load(resolved_path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError("checkpoint must contain a dictionary")
    required_keys = {
        "model_name",
        "model_state_dict",
        "joint_input_dimension",
        "feature_dimension",
        "hidden_dimensions",
    }
    missing_keys = required_keys.difference(checkpoint)
    if missing_keys:
        missing_names = ", ".join(sorted(missing_keys))
        raise ValueError(f"checkpoint is missing required entries: {missing_names}")
    if checkpoint["model_name"] != "SE3NN":
        raise ValueError("checkpoint model_name must be SE3NN")
    if checkpoint["joint_input_dimension"] != PANDA_INPUT_DIMENSION:
        raise ValueError("checkpoint joint_input_dimension must be 7")
    if checkpoint["feature_dimension"] != PANDA_SE3_FEATURE_DIMENSION:
        raise ValueError("checkpoint feature_dimension must be 84")
    try:
        hidden_dimensions = tuple(int(value) for value in checkpoint["hidden_dimensions"])
    except (TypeError, ValueError) as error:
        raise ValueError("checkpoint hidden_dimensions must be a sequence") from error
    model = SE3NN(hidden_dimensions=hidden_dimensions)
    try:
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    except (RuntimeError, TypeError) as error:
        raise ValueError("checkpoint model_state_dict is incompatible") from error
    return resolved_path, model, hidden_dimensions


def select_evaluation_device(requested_device: str) -> torch.device:
    """CUDA, MPS, CPU 우선순위 또는 명시 요청으로 평가 장치를 선택한다."""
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
    """summary에 기록할 실제 장치 이름을 반환한다."""
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    if device.type == "mps":
        return "Apple Metal Performance Shaders"
    return "CPU"


def _run_panda_none_evaluation(
    *,
    checkpoint_path: str | Path,
    test_dataset_path: str | Path,
    output_directory: str | Path,
    checkpoint_loader: Callable[
        [str | Path],
        tuple[Path, nn.Module, tuple[int, ...]],
    ],
    model_summary_factory: Callable[
        [nn.Module, tuple[int, ...]],
        dict[str, object],
    ],
    settings: PandaJointNNEvaluationSettings | None = None,
    overwrite: bool = False,
) -> PandaJointNNEvaluationRun:
    """지정한 Panda none 모델을 공통 test protocol로 평가하고 저장한다."""
    if settings is None:
        settings = PandaJointNNEvaluationSettings()
    elif not isinstance(settings, PandaJointNNEvaluationSettings):
        raise TypeError("settings must be a PandaJointNNEvaluationSettings")
    (
        resolved_output_directory,
        summary_path,
        predictions_path,
    ) = _check_output_targets(output_directory, overwrite=overwrite)

    total_start = perf_counter()
    load_start = perf_counter()
    resolved_checkpoint_path, model, hidden_dimensions = checkpoint_loader(
        checkpoint_path
    )
    resolved_dataset_path, joint_angles, true_distances = _load_test_dataset(
        test_dataset_path
    )
    checkpoint_sha256 = _sha256_file(resolved_checkpoint_path)
    dataset_sha256 = _sha256_file(resolved_dataset_path)
    load_seconds = perf_counter() - load_start
    evaluation_device = select_evaluation_device(settings.requested_device)

    prediction = predict_fixed_dataset_distances(
        model,
        joint_angles,
        batch_size=settings.batch_size,
        device=evaluation_device,
    )
    metrics_start = perf_counter()
    regression_metrics = calculate_distance_regression_metrics(
        true_distances,
        prediction.predicted_distances,
        near_boundary_distance=settings.near_boundary_distance,
    )
    classification_metrics = calculate_collision_classification_metrics(
        true_distances,
        prediction.predicted_distances,
        near_boundary_distance=settings.near_boundary_distance,
    )
    metrics_seconds = perf_counter() - metrics_start

    resolved_output_directory.mkdir(parents=True, exist_ok=True)
    prediction_save_start = perf_counter()
    np.savez_compressed(
        predictions_path,
        predicted_distances=prediction.predicted_distances,
    )
    prediction_save_seconds = perf_counter() - prediction_save_start
    predictions_sha256 = _sha256_file(predictions_path)
    summary: dict[str, object] = {
        "checkpoint": {
            "path": str(resolved_checkpoint_path),
            "sha256": checkpoint_sha256,
        },
        "test_dataset": {
            "path": str(resolved_dataset_path),
            "sha256": dataset_sha256,
            "sample_count": int(joint_angles.shape[0]),
            "joint_angles_shape": list(joint_angles.shape),
            "distances_shape": list(true_distances.shape),
        },
        "model": {
            **model_summary_factory(model, hidden_dimensions),
            "parameter_count": sum(
                parameter.numel() for parameter in model.parameters()
            ),
        },
        "settings": asdict(settings),
        "regression_metrics": asdict(regression_metrics),
        "classification_metrics": asdict(classification_metrics),
        "execution": {
            "selected_device": str(evaluation_device),
            "device_name": _device_name(evaluation_device),
            "torch_version": torch.__version__,
            "load_seconds": load_seconds,
            "inference_seconds": prediction.inference_seconds,
            "metrics_seconds": metrics_seconds,
            "prediction_save_seconds": prediction_save_seconds,
            "elapsed_before_summary_write_seconds": perf_counter() - total_start,
        },
        "predictions": {
            "path": str(predictions_path),
            "sha256": predictions_sha256,
            "shape": list(prediction.predicted_distances.shape),
            "dtype": str(prediction.predicted_distances.dtype),
        },
    }
    with summary_path.open("w", encoding="utf-8") as summary_file:
        json.dump(summary, summary_file, indent=2, sort_keys=True)
        summary_file.write("\n")

    return PandaJointNNEvaluationRun(
        predicted_distances=prediction.predicted_distances,
        summary=summary,
        summary_path=summary_path,
        predictions_path=predictions_path,
    )


def run_panda_joint_nn_evaluation(
    *,
    checkpoint_path: str | Path,
    test_dataset_path: str | Path,
    output_directory: str | Path,
    settings: PandaJointNNEvaluationSettings | None = None,
    overwrite: bool = False,
) -> PandaJointNNEvaluationRun:
    """Panda JointNN none checkpoint를 기존 test protocol로 평가한다."""
    return _run_panda_none_evaluation(
        checkpoint_path=checkpoint_path,
        test_dataset_path=test_dataset_path,
        output_directory=output_directory,
        checkpoint_loader=_load_model_checkpoint,
        model_summary_factory=lambda _model, hidden_dimensions: {
            "name": "JointNN",
            "input_dimension": PANDA_INPUT_DIMENSION,
            "hidden_dimensions": list(hidden_dimensions),
        },
        settings=settings,
        overwrite=overwrite,
    )


def run_panda_se3_nn_evaluation(
    *,
    checkpoint_path: str | Path,
    test_dataset_path: str | Path,
    output_directory: str | Path,
    settings: PandaJointNNEvaluationSettings | None = None,
    overwrite: bool = False,
) -> PandaJointNNEvaluationRun:
    """Panda SE3NN none checkpoint를 같은 test protocol로 평가한다."""
    return _run_panda_none_evaluation(
        checkpoint_path=checkpoint_path,
        test_dataset_path=test_dataset_path,
        output_directory=output_directory,
        checkpoint_loader=_load_se3_model_checkpoint,
        model_summary_factory=lambda _model, hidden_dimensions: {
            "name": "SE3NN",
            "joint_input_dimension": PANDA_INPUT_DIMENSION,
            "feature_dimension": PANDA_SE3_FEATURE_DIMENSION,
            "hidden_dimensions": list(hidden_dimensions),
        },
        settings=settings,
        overwrite=overwrite,
    )


def _build_argument_parser() -> argparse.ArgumentParser:
    """Panda JointNN 및 SE3NN test 평가 CLI를 정의한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=SUPPORTED_MODELS,
        default="joint",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="defaults to the selected model's none checkpoint",
    )
    parser.add_argument(
        "--test-dataset",
        type=Path,
        default=DEFAULT_TEST_DATASET_PATH,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="defaults to a model-specific test output directory",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_INFERENCE_BATCH_SIZE,
    )
    parser.add_argument(
        "--near-boundary-distance",
        type=float,
        default=DEFAULT_NEAR_BOUNDARY_DISTANCE,
    )
    parser.add_argument(
        "--device",
        choices=SUPPORTED_DEVICE_REQUESTS,
        default="auto",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    """CLI 설정으로 선택한 Panda none 모델을 test dataset에서 평가한다."""
    arguments = _build_argument_parser().parse_args()
    checkpoint_path = arguments.checkpoint
    if checkpoint_path is None:
        checkpoint_path = (
            DEFAULT_CHECKPOINT_PATH
            if arguments.model == "joint"
            else DEFAULT_SE3_CHECKPOINT_PATH
        )
    output_directory = arguments.output_dir
    if output_directory is None:
        output_directory = (
            DEFAULT_OUTPUT_DIRECTORY
            if arguments.model == "joint"
            else DEFAULT_SE3_OUTPUT_DIRECTORY
        )
    settings = PandaJointNNEvaluationSettings(
        batch_size=arguments.batch_size,
        near_boundary_distance=arguments.near_boundary_distance,
        requested_device=arguments.device,
    )
    selected_device = select_evaluation_device(settings.requested_device)
    print(f"model: {arguments.model}", flush=True)
    print(f"checkpoint: {checkpoint_path}", flush=True)
    print(f"test dataset: {arguments.test_dataset}", flush=True)
    print(f"output directory: {output_directory}", flush=True)
    print(f"selected device: {selected_device}", flush=True)
    print(f"device name: {_device_name(selected_device)}", flush=True)
    evaluation_runner = run_panda_joint_nn_evaluation
    if arguments.model == "se3":
        evaluation_runner = run_panda_se3_nn_evaluation
    result = evaluation_runner(
        checkpoint_path=checkpoint_path,
        test_dataset_path=arguments.test_dataset,
        output_directory=output_directory,
        settings=settings,
        overwrite=arguments.overwrite,
    )
    regression = result.summary["regression_metrics"]
    classification = result.summary["classification_metrics"]
    execution = result.summary["execution"]
    print(f"test MSE: {regression['mse']:.10f}")
    print(f"near test MSE: {regression['near_mse']:.10f}")
    print(f"accuracy: {classification['accuracy']:.10f}")
    print(f"near accuracy: {classification['near_accuracy']:.10f}")
    print(f"AUROC: {classification['auroc']:.10f}")
    print(f"near AUROC: {classification['near_auroc']:.10f}")
    print(f"inference seconds: {execution['inference_seconds']:.3f}")
    print(f"summary: {result.summary_path}")
    print(f"predictions: {result.predictions_path}")


if __name__ == "__main__":
    main()
