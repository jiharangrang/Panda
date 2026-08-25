"""논문식 none/active와 관절/링크 자세 표현 ablation을 실행한다."""

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from numpy.typing import ArrayLike, NDArray
from torch import nn

from snu_alcd.active_learning.trainer import run_active_learning_step
from snu_alcd.collision.planar_circle import CircleObstacle
from snu_alcd.data.planar_2r import (
    DEFAULT_JOINT_LIMITS,
    calculate_planar_2r_distances,
    generate_uniform_planar_2r_dataset,
)
from snu_alcd.evaluation.collision_metrics import (
    calculate_collision_classification_metrics,
)
from snu_alcd.experiments.ablation_protocol import (
    AblationCondition,
    AblationProtocol,
    ModelRepresentation,
    TrainingProcedure,
)
from snu_alcd.models.joint_nn import JointNN
from snu_alcd.models.se2_nn import SE2NN
from snu_alcd.training.supervised import TrainingHistory, train_model


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIRECTORY = PROJECT_ROOT / "outputs" / "stage7_ablation"
DEFAULT_LINK_LENGTHS = (1.0, 0.8)
DEFAULT_OBSTACLES = (
    CircleObstacle(center=(-0.25, -1.0), radius=0.5),
    CircleObstacle(center=(0.5, 1.0), radius=0.25),
)


@dataclass(frozen=True)
class ConditionMetrics:
    """한 ablation 조건의 독립 validation, test 및 데이터 분포 성능."""

    validation_mse: float
    test_mse: float
    test_collision_accuracy: float
    test_collision_auroc: float
    near_boundary_test_accuracy: float
    near_boundary_test_auroc: float
    near_boundary_test_sample_count: int
    final_training_near_boundary_ratio: float
    total_training_epochs: int
    ground_truth_label_count: int
    parameter_count: int


@dataclass
class ConditionResult:
    """한 조건의 모델, 학습 기록, 최종 데이터, 예측 및 지표."""

    condition: AblationCondition
    model: nn.Module
    training_histories: tuple[TrainingHistory, ...]
    final_training_joint_angles: NDArray[np.float64]
    final_training_distances: NDArray[np.float64]
    test_predictions: NDArray[np.float32]
    metrics: ConditionMetrics


@dataclass
class Stage7AblationResult:
    """네 조건이 공유하는 데이터와 조건별 학습 결과."""

    initial_training_joint_angles: NDArray[np.float64]
    initial_training_distances: NDArray[np.float64]
    validation_joint_angles: NDArray[np.float64]
    validation_distances: NDArray[np.float64]
    test_joint_angles: NDArray[np.float64]
    test_distances: NDArray[np.float64]
    condition_results: dict[str, ConditionResult]


def _select_training_device() -> torch.device:
    """사용 가능한 CUDA, MPS, CPU 중 학습 장치를 선택한다."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _validated_environment(
    link_lengths: ArrayLike,
    obstacles: Sequence[CircleObstacle],
) -> tuple[NDArray[np.float64], tuple[CircleObstacle, ...]]:
    """2R 링크 길이와 원 장애물을 실험용 불변 값으로 통일한다."""
    lengths = np.asarray(link_lengths, dtype=float)
    obstacle_tuple = tuple(obstacles)

    if lengths.shape != (2,):
        raise ValueError("link_lengths must have shape (2,) for the 2R experiment")
    if not np.all(np.isfinite(lengths)) or np.any(lengths <= 0.0):
        raise ValueError("link_lengths must contain positive finite values")
    if not obstacle_tuple:
        raise ValueError("obstacles must contain at least one CircleObstacle")
    if not all(isinstance(obstacle, CircleObstacle) for obstacle in obstacle_tuple):
        raise TypeError("obstacles must contain only CircleObstacle values")

    return lengths, obstacle_tuple


def _create_model(
    condition: AblationCondition,
    *,
    link_lengths: NDArray[np.float64],
    protocol: AblationProtocol,
) -> nn.Module:
    """공통 seed에서 관절 또는 링크 자세 입력 모델을 생성한다."""
    torch.manual_seed(protocol.model_random_seed)

    if condition.representation is ModelRepresentation.JOINT:
        return JointNN(
            input_dimension=2,
            hidden_dimensions=protocol.hidden_dimensions,
        )
    if condition.representation is ModelRepresentation.LINK_POSE:
        return SE2NN(
            link_lengths=link_lengths,
            hidden_dimensions=protocol.hidden_dimensions,
        )

    raise ValueError(f"unsupported representation: {condition.representation}")


def _predict_distances(
    model: nn.Module,
    joint_angles: NDArray[np.float64],
    *,
    device: torch.device,
) -> NDArray[np.float32]:
    """작은 2R validation 또는 test split 전체의 거리를 예측한다."""
    joint_angle_tensor = torch.as_tensor(
        joint_angles,
        dtype=torch.float32,
        device=device,
    )
    was_training = model.training
    model.to(device)
    model.eval()

    with torch.no_grad():
        predictions = model(joint_angle_tensor).cpu().numpy()

    if was_training:
        model.train()

    return predictions


def _train_none_condition(
    model: nn.Module,
    *,
    initial_training_joint_angles: NDArray[np.float64],
    initial_training_distances: NDArray[np.float64],
    validation_joint_angles: NDArray[np.float64],
    validation_distances: NDArray[np.float64],
    protocol: AblationProtocol,
    device: torch.device,
) -> tuple[
    tuple[TrainingHistory, ...],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """고정된 초기 데이터로 active와 같은 총 epoch만큼 학습한다."""
    fixed_joint_angles = initial_training_joint_angles.copy()
    fixed_distances = initial_training_distances.copy()
    history = train_model(
        model=model,
        joint_angles=fixed_joint_angles,
        target_distances=fixed_distances,
        validation_joint_angles=validation_joint_angles,
        validation_target_distances=validation_distances,
        epochs=protocol.total_training_epochs,
        batch_size=protocol.batch_size,
        learning_rate=protocol.learning_rate,
        device=device,
        seed=protocol.model_random_seed,
    )

    return (history,), fixed_joint_angles, fixed_distances


def _train_active_condition(
    model: nn.Module,
    *,
    initial_training_joint_angles: NDArray[np.float64],
    initial_training_distances: NDArray[np.float64],
    validation_joint_angles: NDArray[np.float64],
    validation_distances: NDArray[np.float64],
    link_lengths: NDArray[np.float64],
    obstacles: tuple[CircleObstacle, ...],
    protocol: AblationProtocol,
    device: torch.device,
) -> tuple[
    tuple[TrainingHistory, ...],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """초기 학습 후 경계 표본 교체와 재학습을 반복한다."""
    training_joint_angles = initial_training_joint_angles.copy()
    training_distances = initial_training_distances.copy()
    histories = [
        train_model(
            model=model,
            joint_angles=training_joint_angles,
            target_distances=training_distances,
            validation_joint_angles=validation_joint_angles,
            validation_target_distances=validation_distances,
            epochs=protocol.initial_epochs,
            batch_size=protocol.batch_size,
            learning_rate=protocol.learning_rate,
            device=device,
            seed=protocol.model_random_seed,
        )
    ]

    def ground_truth_distance_function(
        joint_angles: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        return calculate_planar_2r_distances(
            joint_angles=joint_angles,
            link_lengths=link_lengths,
            obstacles=obstacles,
        )

    for active_iteration in range(1, protocol.number_of_active_iterations + 1):
        step_result = run_active_learning_step(
            model=model,
            joint_angles=training_joint_angles,
            distances=training_distances,
            validation_joint_angles=validation_joint_angles,
            validation_distances=validation_distances,
            ground_truth_distance_function=ground_truth_distance_function,
            joint_limits=DEFAULT_JOINT_LIMITS,
            number_of_new_samples=protocol.number_of_replaced_samples,
            sigma_e=protocol.boundary_scale,
            proposal_scale=protocol.proposal_scale,
            minimum_uniform_value=protocol.minimum_uniform_value,
            maximum_steps=protocol.mcmc_steps,
            periodic_joints=(True, True),
            epochs=protocol.epochs_per_active_iteration,
            batch_size=protocol.batch_size,
            learning_rate=protocol.learning_rate,
            device=device,
            sampling_seed=protocol.sampling_seed_offset + active_iteration,
            replacement_seed=(
                protocol.replacement_seed_offset + active_iteration
            ),
            training_seed=protocol.training_seed_offset + active_iteration,
        )
        training_joint_angles = step_result.updated_joint_angles
        training_distances = step_result.updated_distances
        histories.append(step_result.training_history)

    return tuple(histories), training_joint_angles, training_distances


def _calculate_condition_metrics(
    *,
    model: nn.Module,
    training_histories: tuple[TrainingHistory, ...],
    final_training_distances: NDArray[np.float64],
    validation_predictions: NDArray[np.float32],
    validation_distances: NDArray[np.float64],
    test_predictions: NDArray[np.float32],
    test_distances: NDArray[np.float64],
    condition: AblationCondition,
    protocol: AblationProtocol,
) -> ConditionMetrics:
    """공통 test의 회귀 및 논문식 충돌 분류 지표를 계산한다."""
    total_training_epochs = sum(
        len(history.training_losses) for history in training_histories
    )
    if total_training_epochs != protocol.total_training_epochs:
        raise RuntimeError("condition training epochs must match the protocol")

    classification_metrics = calculate_collision_classification_metrics(
        test_distances,
        test_predictions,
        near_boundary_distance=protocol.near_boundary_distance,
    )
    near_training_mask = (
        np.abs(final_training_distances[:, 0])
        <= protocol.near_boundary_distance
    )

    return ConditionMetrics(
        validation_mse=float(
            np.mean(np.square(validation_predictions - validation_distances))
        ),
        test_mse=float(np.mean(np.square(test_predictions - test_distances))),
        test_collision_accuracy=classification_metrics.accuracy,
        test_collision_auroc=classification_metrics.auroc,
        near_boundary_test_accuracy=classification_metrics.near_accuracy,
        near_boundary_test_auroc=classification_metrics.near_auroc,
        near_boundary_test_sample_count=classification_metrics.near_sample_count,
        final_training_near_boundary_ratio=float(np.mean(near_training_mask)),
        total_training_epochs=total_training_epochs,
        ground_truth_label_count=protocol.ground_truth_label_count(
            condition.training_procedure
        ),
        parameter_count=sum(
            parameter.numel() for parameter in model.parameters()
        ),
    )


def _run_condition(
    condition: AblationCondition,
    *,
    initial_training_joint_angles: NDArray[np.float64],
    initial_training_distances: NDArray[np.float64],
    validation_joint_angles: NDArray[np.float64],
    validation_distances: NDArray[np.float64],
    test_joint_angles: NDArray[np.float64],
    test_distances: NDArray[np.float64],
    link_lengths: NDArray[np.float64],
    obstacles: tuple[CircleObstacle, ...],
    protocol: AblationProtocol,
    device: torch.device,
) -> ConditionResult:
    """한 모델을 해당 none 또는 active 절차로 학습하고 평가한다."""
    model = _create_model(
        condition,
        link_lengths=link_lengths,
        protocol=protocol,
    )

    if condition.training_procedure is TrainingProcedure.NONE:
        histories, final_joint_angles, final_distances = _train_none_condition(
            model,
            initial_training_joint_angles=initial_training_joint_angles,
            initial_training_distances=initial_training_distances,
            validation_joint_angles=validation_joint_angles,
            validation_distances=validation_distances,
            protocol=protocol,
            device=device,
        )
    else:
        histories, final_joint_angles, final_distances = _train_active_condition(
            model,
            initial_training_joint_angles=initial_training_joint_angles,
            initial_training_distances=initial_training_distances,
            validation_joint_angles=validation_joint_angles,
            validation_distances=validation_distances,
            link_lengths=link_lengths,
            obstacles=obstacles,
            protocol=protocol,
            device=device,
        )

    validation_predictions = _predict_distances(
        model,
        validation_joint_angles,
        device=device,
    )
    test_predictions = _predict_distances(
        model,
        test_joint_angles,
        device=device,
    )
    metrics = _calculate_condition_metrics(
        model=model,
        training_histories=histories,
        final_training_distances=final_distances,
        validation_predictions=validation_predictions,
        validation_distances=validation_distances,
        test_predictions=test_predictions,
        test_distances=test_distances,
        condition=condition,
        protocol=protocol,
    )

    return ConditionResult(
        condition=condition,
        model=model,
        training_histories=histories,
        final_training_joint_angles=final_joint_angles,
        final_training_distances=final_distances,
        test_predictions=test_predictions,
        metrics=metrics,
    )


def _save_results(
    output_directory: Path,
    result: Stage7AblationResult,
    *,
    link_lengths: NDArray[np.float64],
    obstacles: tuple[CircleObstacle, ...],
    protocol: AblationProtocol,
) -> None:
    """공유 데이터와 조건별 모델, 기록, 예측 및 지표를 저장한다."""
    output_directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_directory / "initial_training_dataset.npz",
        joint_angles=result.initial_training_joint_angles,
        distances=result.initial_training_distances,
    )
    np.savez_compressed(
        output_directory / "validation_dataset.npz",
        joint_angles=result.validation_joint_angles,
        distances=result.validation_distances,
    )
    np.savez_compressed(
        output_directory / "test_dataset.npz",
        joint_angles=result.test_joint_angles,
        distances=result.test_distances,
    )

    prediction_payload: dict[str, NDArray[np.generic]] = {
        "ground_truth": result.test_distances,
    }
    final_dataset_payload: dict[str, NDArray[np.generic]] = {}
    history_payload: dict[str, NDArray[np.generic]] = {}
    metrics_payload: dict[str, object] = {
        "protocol": asdict(protocol),
        "environment": {
            "link_lengths": link_lengths.tolist(),
            "obstacles": [
                {"center": list(obstacle.center), "radius": obstacle.radius}
                for obstacle in obstacles
            ],
        },
        "conditions": {},
    }
    condition_metrics_payload = metrics_payload["conditions"]
    if not isinstance(condition_metrics_payload, dict):
        raise RuntimeError("conditions metrics payload must be a dictionary")

    for name, condition_result in result.condition_results.items():
        prediction_payload[name] = condition_result.test_predictions
        final_dataset_payload[f"{name}_joint_angles"] = (
            condition_result.final_training_joint_angles
        )
        final_dataset_payload[f"{name}_distances"] = (
            condition_result.final_training_distances
        )
        phase_lengths = np.asarray(
            [
                len(history.training_losses)
                for history in condition_result.training_histories
            ],
            dtype=int,
        )
        history_payload[f"{name}_phase_lengths"] = phase_lengths
        history_payload[f"{name}_training_losses"] = np.concatenate(
            [
                np.asarray(history.training_losses, dtype=float)
                for history in condition_result.training_histories
            ]
        )
        history_payload[f"{name}_validation_losses"] = np.concatenate(
            [
                np.asarray(history.validation_losses, dtype=float)
                for history in condition_result.training_histories
            ]
        )
        condition_metrics_payload[name] = {
            "representation": condition_result.condition.representation.value,
            "training_procedure": (
                condition_result.condition.training_procedure.value
            ),
            "metrics": asdict(condition_result.metrics),
        }

        condition_result.model.to("cpu")
        torch.save(
            {
                "condition": name,
                "model_state_dict": condition_result.model.state_dict(),
                "link_lengths": link_lengths.tolist(),
                "hidden_dimensions": protocol.hidden_dimensions,
                "protocol": asdict(protocol),
            },
            output_directory / f"{name}.pt",
        )

    np.savez_compressed(
        output_directory / "test_predictions.npz",
        **prediction_payload,
    )
    np.savez_compressed(
        output_directory / "final_training_datasets.npz",
        **final_dataset_payload,
    )
    np.savez_compressed(
        output_directory / "training_histories.npz",
        **history_payload,
    )
    with (output_directory / "ablation_metrics.json").open(
        "w",
        encoding="utf-8",
    ) as metrics_file:
        json.dump(metrics_payload, metrics_file, indent=2, ensure_ascii=False)
        metrics_file.write("\n")


def run_stage7_ablation(
    *,
    protocol: AblationProtocol = AblationProtocol(),
    link_lengths: ArrayLike = DEFAULT_LINK_LENGTHS,
    obstacles: Sequence[CircleObstacle] = DEFAULT_OBSTACLES,
    output_directory: Path = OUTPUT_DIRECTORY,
    device: str | torch.device | None = None,
    verbose: bool = True,
) -> Stage7AblationResult:
    """공유 데이터로 네 ablation 조건을 학습하고 저장한다."""
    lengths, obstacle_tuple = _validated_environment(link_lengths, obstacles)
    training_device = (
        _select_training_device() if device is None else torch.device(device)
    )
    initial_training_joint_angles, initial_training_distances = (
        generate_uniform_planar_2r_dataset(
            num_samples=protocol.number_of_training_samples,
            link_lengths=lengths,
            obstacles=obstacle_tuple,
            seed=protocol.training_data_random_seed,
        )
    )
    validation_joint_angles, validation_distances = (
        generate_uniform_planar_2r_dataset(
            num_samples=protocol.number_of_validation_samples,
            link_lengths=lengths,
            obstacles=obstacle_tuple,
            seed=protocol.validation_data_random_seed,
        )
    )
    test_joint_angles, test_distances = generate_uniform_planar_2r_dataset(
        num_samples=protocol.number_of_test_samples,
        link_lengths=lengths,
        obstacles=obstacle_tuple,
        seed=protocol.test_data_random_seed,
    )

    condition_results: dict[str, ConditionResult] = {}
    for condition in protocol.conditions():
        if verbose:
            print(f"running condition: {condition.name}", flush=True)
        condition_results[condition.name] = _run_condition(
            condition,
            initial_training_joint_angles=initial_training_joint_angles,
            initial_training_distances=initial_training_distances,
            validation_joint_angles=validation_joint_angles,
            validation_distances=validation_distances,
            test_joint_angles=test_joint_angles,
            test_distances=test_distances,
            link_lengths=lengths,
            obstacles=obstacle_tuple,
            protocol=protocol,
            device=training_device,
        )

    result = Stage7AblationResult(
        initial_training_joint_angles=initial_training_joint_angles,
        initial_training_distances=initial_training_distances,
        validation_joint_angles=validation_joint_angles,
        validation_distances=validation_distances,
        test_joint_angles=test_joint_angles,
        test_distances=test_distances,
        condition_results=condition_results,
    )
    _save_results(
        output_directory,
        result,
        link_lengths=lengths,
        obstacles=obstacle_tuple,
        protocol=protocol,
    )

    return result


def _print_metrics(name: str, metrics: ConditionMetrics) -> None:
    """한 조건의 논문식 핵심 지표를 한 줄로 출력한다."""
    print(
        f"{name}: MSE={metrics.test_mse:.8f}, "
        f"accuracy={metrics.test_collision_accuracy:.4%}, "
        f"AUROC={metrics.test_collision_auroc:.6f}, "
        f"near accuracy={metrics.near_boundary_test_accuracy:.4%}, "
        f"near AUROC={metrics.near_boundary_test_auroc:.6f}",
        flush=True,
    )


def main() -> None:
    """기본 축소 논문 설정으로 Stage 7 ablation을 실행한다."""
    device = _select_training_device()
    print(f"training device: {device}", flush=True)
    result = run_stage7_ablation(device=device)
    for name, condition_result in result.condition_results.items():
        _print_metrics(name, condition_result.metrics)
    print(f"outputs: {OUTPUT_DIRECTORY}", flush=True)


if __name__ == "__main__":
    main()
