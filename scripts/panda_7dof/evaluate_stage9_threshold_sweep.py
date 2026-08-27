"""기존 Panda Stage 9 예측을 여러 실제 거리 경계에서 재평가한다."""

import argparse
import csv
import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from snu_alcd.evaluation.collision_metrics import calculate_binary_auroc


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TEST_DATASET_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "stage9_3_panda_uniform_hybrid_test_n1000000_w8_seed1"
    / "uniform_dataset.npz"
)
DEFAULT_EVALUATION_DIRECTORIES = {
    "joint_none": (
        PROJECT_ROOT / "outputs" / "stage9_5_panda_joint_nn_none_test"
    ),
    "joint_active": (
        PROJECT_ROOT / "outputs" / "stage9_7_panda_joint_nn_active_test"
    ),
    "se3_none": (
        PROJECT_ROOT / "outputs" / "stage9_9_panda_se3_nn_none_test"
    ),
    "se3_active": (
        PROJECT_ROOT / "outputs" / "stage9_11_panda_se3_nn_active_test"
    ),
}
DEFAULT_OUTPUT_DIRECTORY = (
    PROJECT_ROOT / "outputs" / "stage9_13_panda_threshold_sweep"
)
DEFAULT_THRESHOLDS = (0.005, 0.01, 0.02, 0.05, 0.1)
CONDITION_KEYS = (
    "joint_none",
    "joint_active",
    "se3_none",
    "se3_active",
)
SUMMARY_NAME = "threshold_sweep_summary.json"
CSV_NAME = "threshold_sweep_metrics.csv"


@dataclass(frozen=True)
class ThresholdMetrics:
    """한 모델과 실제 거리 경계에서 계산한 near-boundary 지표."""

    threshold_m: float
    near_sample_count: int
    near_sample_ratio: float
    near_collision_sample_count: int
    near_collision_ratio: float
    near_mse: float
    near_accuracy: float
    near_auroc: float


@dataclass(frozen=True)
class ConditionSweep:
    """한 Stage 9 조건의 provenance, 전체 지표, 경계별 지표."""

    key: str
    model_name: str
    procedure: str
    evaluation_directory: str
    prediction_path: str
    prediction_sha256: str
    mse: float
    accuracy: float
    auroc: float
    thresholds: tuple[ThresholdMetrics, ...]


@dataclass(frozen=True)
class ThresholdSweepResult:
    """동일한 고정 test set에서 계산한 네 조건의 경계 sweep."""

    test_dataset_path: str
    test_dataset_sha256: str
    sample_count: int
    collision_sample_count: int
    thresholds_m: tuple[float, ...]
    conditions: tuple[ConditionSweep, ...]


@dataclass(frozen=True)
class ThresholdSweepArtifacts:
    """저장된 machine-readable 결과 파일."""

    summary_path: Path
    csv_path: Path


def _sha256_file(path: Path) -> str:
    """파일의 SHA-256을 계산한다."""
    with path.open("rb") as input_file:
        return hashlib.file_digest(input_file, "sha256").hexdigest()


def _mapping(value: object, *, name: str) -> Mapping[str, Any]:
    """JSON 값이 mapping인지 확인한다."""
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    return value


def _validate_thresholds(values: Sequence[float]) -> tuple[float, ...]:
    """경계 목록을 양수·유한·오름차순인 고유 float tuple로 만든다."""
    if isinstance(values, (str, bytes)) or len(values) == 0:
        raise ValueError("thresholds must contain at least one value")
    thresholds = tuple(float(value) for value in values)
    if any(not math.isfinite(value) or value <= 0.0 for value in thresholds):
        raise ValueError("thresholds must contain only positive finite values")
    if any(left >= right for left, right in zip(thresholds, thresholds[1:])):
        raise ValueError("thresholds must be unique and strictly increasing")
    return thresholds


def _load_npz_distance_vector(
    path: Path,
    *,
    key: str,
    name: str,
) -> NDArray[np.float64]:
    """NPZ의 거리 열을 유한한 float64 벡터로 읽는다."""
    if not path.is_file():
        raise FileNotFoundError(f"{name} does not exist: {path}")
    with np.load(path, allow_pickle=False) as archive:
        if key not in archive.files:
            raise ValueError(f"{name} must contain the key {key!r}")
        array = np.asarray(archive[key], dtype=float)
    if array.ndim == 1:
        vector = array
    elif array.ndim == 2 and array.shape[1] == 1:
        vector = array[:, 0]
    else:
        raise ValueError(f"{name} distances must have shape (N,) or (N, 1)")
    if vector.size == 0 or not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} distances must be non-empty and finite")
    return vector


def _read_evaluation_summary(path: Path) -> Mapping[str, Any]:
    """평가 summary JSON을 읽는다."""
    if not path.is_file():
        raise FileNotFoundError(f"evaluation summary does not exist: {path}")
    with path.open(encoding="utf-8") as summary_file:
        return _mapping(json.load(summary_file), name="evaluation summary")


def _load_condition_predictions(
    *,
    key: str,
    evaluation_directory: Path,
    test_dataset_sha256: str,
    sample_count: int,
) -> tuple[str, str, Path, str, NDArray[np.float64]]:
    """한 조건의 summary 계약과 실제 prediction artifact를 검증한다."""
    summary = _read_evaluation_summary(
        evaluation_directory / "evaluation_summary.json"
    )
    expected_model_name = "JointNN" if key.startswith("joint_") else "SE3NN"
    expected_procedure = "active" if key.endswith("_active") else "none"
    model = _mapping(summary.get("model"), name="model")
    if model.get("name") != expected_model_name:
        raise ValueError(
            f"{key} must use model {expected_model_name}, "
            f"got {model.get('name')}"
        )

    test_dataset = _mapping(summary.get("test_dataset"), name="test_dataset")
    if test_dataset.get("sha256") != test_dataset_sha256:
        raise ValueError(f"{key} test dataset SHA-256 does not match")
    if test_dataset.get("sample_count") != sample_count:
        raise ValueError(f"{key} test sample count does not match")

    prediction_metadata = _mapping(
        summary.get("predictions"),
        name="predictions",
    )
    prediction_path = evaluation_directory / "predictions.npz"
    prediction_sha256 = _sha256_file(prediction_path)
    if prediction_metadata.get("sha256") != prediction_sha256:
        raise ValueError(f"{key} prediction SHA-256 does not match")
    if prediction_metadata.get("shape") != [sample_count, 1]:
        raise ValueError(f"{key} prediction metadata shape does not match")

    predictions = _load_npz_distance_vector(
        prediction_path,
        key="predicted_distances",
        name=f"{key} predictions",
    )
    if predictions.size != sample_count:
        raise ValueError(f"{key} predictions must contain {sample_count} samples")
    return (
        expected_model_name,
        expected_procedure,
        prediction_path,
        prediction_sha256,
        predictions,
    )


def _calculate_condition_sweep(
    *,
    key: str,
    evaluation_directory: Path,
    true_distances: NDArray[np.float64],
    predictions: NDArray[np.float64],
    model_name: str,
    procedure: str,
    prediction_path: Path,
    prediction_sha256: str,
    thresholds: tuple[float, ...],
) -> ConditionSweep:
    """한 모델의 전체 지표와 각 실제 거리 경계 지표를 계산한다."""
    collision_labels = true_distances <= 0.0
    predicted_collision_labels = predictions <= 0.0
    collision_scores = -predictions
    squared_errors = np.square(predictions - true_distances)

    threshold_results = []
    for threshold in thresholds:
        near_mask = np.abs(true_distances) <= threshold
        near_sample_count = int(np.sum(near_mask))
        if near_sample_count == 0:
            raise ValueError(
                f"{key} has no samples within threshold {threshold} m"
            )
        near_labels = collision_labels[near_mask]
        near_collision_count = int(np.sum(near_labels))
        if near_collision_count in (0, near_sample_count):
            raise ValueError(
                f"{key} threshold {threshold} m requires both collision "
                "and non-collision samples for AUROC"
            )
        threshold_results.append(
            ThresholdMetrics(
                threshold_m=threshold,
                near_sample_count=near_sample_count,
                near_sample_ratio=near_sample_count / true_distances.size,
                near_collision_sample_count=near_collision_count,
                near_collision_ratio=near_collision_count / near_sample_count,
                near_mse=float(np.mean(squared_errors[near_mask])),
                near_accuracy=float(
                    np.mean(
                        predicted_collision_labels[near_mask] == near_labels
                    )
                ),
                near_auroc=calculate_binary_auroc(
                    near_labels,
                    collision_scores[near_mask],
                ),
            )
        )

    return ConditionSweep(
        key=key,
        model_name=model_name,
        procedure=procedure,
        evaluation_directory=str(evaluation_directory),
        prediction_path=str(prediction_path),
        prediction_sha256=prediction_sha256,
        mse=float(np.mean(squared_errors)),
        accuracy=float(np.mean(predicted_collision_labels == collision_labels)),
        auroc=calculate_binary_auroc(collision_labels, collision_scores),
        thresholds=tuple(threshold_results),
    )


def evaluate_threshold_sweep(
    *,
    test_dataset_path: str | Path,
    evaluation_directories: Mapping[str, str | Path],
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
) -> ThresholdSweepResult:
    """네 Stage 9 prediction을 같은 test set과 여러 경계에서 평가한다."""
    if set(evaluation_directories) != set(CONDITION_KEYS):
        raise ValueError(
            "evaluation_directories must contain joint_none, joint_active, "
            "se3_none, and se3_active"
        )
    validated_thresholds = _validate_thresholds(thresholds)
    resolved_test_path = Path(test_dataset_path).expanduser().resolve()
    true_distances = _load_npz_distance_vector(
        resolved_test_path,
        key="distances",
        name="test dataset",
    )
    test_dataset_sha256 = _sha256_file(resolved_test_path)

    conditions = []
    for key in CONDITION_KEYS:
        evaluation_directory = (
            Path(evaluation_directories[key]).expanduser().resolve()
        )
        (
            model_name,
            procedure,
            prediction_path,
            prediction_sha256,
            predictions,
        ) = _load_condition_predictions(
            key=key,
            evaluation_directory=evaluation_directory,
            test_dataset_sha256=test_dataset_sha256,
            sample_count=true_distances.size,
        )
        conditions.append(
            _calculate_condition_sweep(
                key=key,
                evaluation_directory=evaluation_directory,
                true_distances=true_distances,
                predictions=predictions,
                model_name=model_name,
                procedure=procedure,
                prediction_path=prediction_path,
                prediction_sha256=prediction_sha256,
                thresholds=validated_thresholds,
            )
        )

    return ThresholdSweepResult(
        test_dataset_path=str(resolved_test_path),
        test_dataset_sha256=test_dataset_sha256,
        sample_count=int(true_distances.size),
        collision_sample_count=int(np.sum(true_distances <= 0.0)),
        thresholds_m=validated_thresholds,
        conditions=tuple(conditions),
    )


def _check_output_targets(
    output_directory: str | Path,
    *,
    overwrite: bool,
) -> tuple[Path, Path, Path]:
    """결과 경로를 만들기 전 기존 artifact 덮어쓰기를 방지한다."""
    if not isinstance(overwrite, bool):
        raise TypeError("overwrite must be a bool")
    directory = Path(output_directory).expanduser().resolve()
    summary_path = directory / SUMMARY_NAME
    csv_path = directory / CSV_NAME
    existing_paths = [path for path in (summary_path, csv_path) if path.exists()]
    if existing_paths and not overwrite:
        names = ", ".join(path.name for path in existing_paths)
        raise FileExistsError(
            "refusing to overwrite existing output files without "
            f"--overwrite: {names}"
        )
    return directory, summary_path, csv_path


def save_threshold_sweep_artifacts(
    result: ThresholdSweepResult,
    *,
    output_directory: str | Path,
    overwrite: bool = False,
) -> ThresholdSweepArtifacts:
    """경계 sweep을 JSON과 long-form CSV로 저장한다."""
    if not isinstance(result, ThresholdSweepResult):
        raise TypeError("result must be a ThresholdSweepResult")
    directory, summary_path, csv_path = _check_output_targets(
        output_directory,
        overwrite=overwrite,
    )
    directory.mkdir(parents=True, exist_ok=True)

    payload = {
        "protocol": {
            "test_dataset_path": result.test_dataset_path,
            "test_dataset_sha256": result.test_dataset_sha256,
            "sample_count": result.sample_count,
            "collision_sample_count": result.collision_sample_count,
            "thresholds_m": list(result.thresholds_m),
            "near_boundary_definition": "absolute ground-truth distance <= threshold",
        },
        "conditions": {
            condition.key: asdict(condition) for condition in result.conditions
        },
    }
    with summary_path.open("w", encoding="utf-8") as summary_file:
        json.dump(payload, summary_file, indent=2, ensure_ascii=False)
        summary_file.write("\n")

    fieldnames = (
        "condition",
        "model",
        "sampling",
        "threshold_m",
        "near_sample_count",
        "near_sample_ratio",
        "near_collision_sample_count",
        "near_collision_ratio",
        "near_mse",
        "near_accuracy",
        "near_auroc",
    )
    with csv_path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for condition in result.conditions:
            for metrics in condition.thresholds:
                writer.writerow(
                    {
                        "condition": condition.key,
                        "model": condition.model_name,
                        "sampling": condition.procedure,
                        **asdict(metrics),
                    }
                )

    return ThresholdSweepArtifacts(
        summary_path=summary_path,
        csv_path=csv_path,
    )


def _build_argument_parser() -> argparse.ArgumentParser:
    """고정 prediction 경계 sweep CLI를 정의한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--test-dataset",
        type=Path,
        default=DEFAULT_TEST_DATASET_PATH,
    )
    for key in CONDITION_KEYS:
        parser.add_argument(
            f"--{key.replace('_', '-')}-dir",
            type=Path,
            default=DEFAULT_EVALUATION_DIRECTORIES[key],
        )
    parser.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=DEFAULT_THRESHOLDS,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIRECTORY,
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    """CLI 입력으로 경계 sweep을 계산하고 저장한다."""
    arguments = _build_argument_parser().parse_args()
    evaluation_directories = {
        key: getattr(arguments, f"{key}_dir") for key in CONDITION_KEYS
    }
    result = evaluate_threshold_sweep(
        test_dataset_path=arguments.test_dataset,
        evaluation_directories=evaluation_directories,
        thresholds=arguments.thresholds,
    )
    artifacts = save_threshold_sweep_artifacts(
        result,
        output_directory=arguments.output_dir,
        overwrite=arguments.overwrite,
    )
    print(f"test samples: {result.sample_count:,}")
    print(f"test dataset SHA-256: {result.test_dataset_sha256}")
    for condition in result.conditions:
        print(f"[{condition.key}]")
        for metrics in condition.thresholds:
            print(
                f"  delta={metrics.threshold_m:.3f} m | "
                f"n={metrics.near_sample_count:,} "
                f"({metrics.near_sample_ratio:.2%}) | "
                f"MSE={metrics.near_mse:.6e} | "
                f"accuracy={metrics.near_accuracy:.6f} | "
                f"AUROC={metrics.near_auroc:.6f}"
            )
    print(f"summary: {artifacts.summary_path}")
    print(f"csv: {artifacts.csv_path}")


if __name__ == "__main__":
    main()
