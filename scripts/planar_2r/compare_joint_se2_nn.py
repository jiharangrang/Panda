"""동일한 uniform 데이터에서 2R JointNN과 SE2NN을 비교한다."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn

from snu_alcd.collision.planar_circle import CircleObstacle
from snu_alcd.configuration_space.planar_2r import (
    compute_obstacle_collision_masks,
)
from snu_alcd.data.planar_2r import generate_uniform_planar_2r_dataset
from snu_alcd.evaluation.collision_metrics import (
    DEFAULT_NEAR_BOUNDARY_DISTANCE,
    calculate_collision_classification_metrics,
)
from snu_alcd.models.joint_nn import DEFAULT_HIDDEN_DIMENSIONS, JointNN
from snu_alcd.models.se2_nn import SE2NN
from snu_alcd.training.supervised import TrainingHistory, train_model


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIRECTORY = PROJECT_ROOT / "outputs" / "stage6_representation_comparison"


@dataclass(frozen=True)
class ComparisonSettings:
    """재현 가능한 두 모델 비교 실험의 공통 설정."""

    number_of_training_samples: int = 500
    number_of_validation_samples: int = 2_000
    number_of_test_samples: int = 2_000
    epochs: int = 500
    batch_size: int = 500
    learning_rate: float = 5e-4
    grid_point_count: int = 361
    inference_batch_size: int = 8192
    near_boundary_distance: float = DEFAULT_NEAR_BOUNDARY_DISTANCE
    random_seed: int = 0
    validation_random_seed: int = 1
    test_random_seed: int = 2
    hidden_dimensions: tuple[int, ...] = DEFAULT_HIDDEN_DIMENSIONS


@dataclass(frozen=True)
class ModelMetrics:
    """학습을 마친 한 모델의 validation 및 독립 test 성능."""

    best_epoch: int
    best_validation_mse: float
    test_mse: float
    test_collision_accuracy: float
    test_collision_auroc: float
    near_boundary_test_accuracy: float
    near_boundary_test_auroc: float
    near_boundary_test_sample_count: int
    grid_collision_accuracy: float
    parameter_count: int


@dataclass
class TrainedModelResult:
    """한 모델의 가중치, 학습 기록, 예측과 평가 결과."""

    model: nn.Module
    history: TrainingHistory
    test_predictions: NDArray[np.float32]
    grid_predictions: NDArray[np.float32]
    metrics: ModelMetrics


@dataclass
class RepresentationComparisonResult:
    """공유 데이터와 JointNN 및 SE2NN 비교 결과."""

    training_joint_angles: NDArray[np.float64]
    training_distances: NDArray[np.float64]
    validation_joint_angles: NDArray[np.float64]
    validation_distances: NDArray[np.float64]
    test_joint_angles: NDArray[np.float64]
    test_distances: NDArray[np.float64]
    joint_angle_values: NDArray[np.float64]
    ground_truth_collision_map: NDArray[np.bool_]
    joint_nn: TrainedModelResult
    se2_nn: TrainedModelResult


def _select_training_device() -> torch.device:
    """사용 가능한 CUDA, MPS, CPU 중 학습 장치를 선택한다."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _predict_distances(
    model: nn.Module,
    joint_angles: NDArray[np.float64],
    *,
    device: torch.device,
    batch_size: int,
) -> NDArray[np.float32]:
    """관절각 batch를 나눠 모델의 거리 예측을 CPU 배열로 반환한다."""
    joint_angle_tensor = torch.as_tensor(joint_angles, dtype=torch.float32)
    prediction_batches: list[Tensor] = []
    was_training = model.training
    model.eval()

    with torch.no_grad():
        for start_index in range(0, joint_angle_tensor.shape[0], batch_size):
            end_index = start_index + batch_size
            batch = joint_angle_tensor[start_index:end_index].to(device)
            prediction_batches.append(model(batch).cpu())

    if was_training:
        model.train()

    return torch.cat(prediction_batches).numpy()


def _predict_distance_map(
    model: nn.Module,
    joint_angle_values: NDArray[np.float64],
    *,
    device: torch.device,
    batch_size: int,
) -> NDArray[np.float32]:
    """관절공간 정사각 격자 전체에서 모델의 거리를 예측한다."""
    q1_grid, q2_grid = np.meshgrid(joint_angle_values, joint_angle_values)
    joint_angle_grid = np.column_stack((q1_grid.ravel(), q2_grid.ravel()))
    predictions = _predict_distances(
        model,
        joint_angle_grid,
        device=device,
        batch_size=batch_size,
    )

    return predictions.reshape(
        joint_angle_values.size,
        joint_angle_values.size,
    )


def _calculate_model_metrics(
    *,
    model: nn.Module,
    history: TrainingHistory,
    test_predictions: NDArray[np.float32],
    test_distances: NDArray[np.float64],
    grid_predictions: NDArray[np.float32],
    ground_truth_collision_map: NDArray[np.bool_],
    near_boundary_distance: float,
) -> ModelMetrics:
    """독립 test와 관절공간 격자에서 한 모델의 성능을 계산한다."""
    if history.best_epoch is None or history.best_validation_loss is None:
        raise RuntimeError("comparison training requires validation results")

    classification_metrics = calculate_collision_classification_metrics(
        test_distances,
        test_predictions,
        near_boundary_distance=near_boundary_distance,
    )
    grid_collision_labels = grid_predictions <= 0.0

    return ModelMetrics(
        best_epoch=int(history.best_epoch),
        best_validation_mse=float(history.best_validation_loss),
        test_mse=float(np.mean(np.square(test_predictions - test_distances))),
        test_collision_accuracy=classification_metrics.accuracy,
        test_collision_auroc=classification_metrics.auroc,
        near_boundary_test_accuracy=classification_metrics.near_accuracy,
        near_boundary_test_auroc=classification_metrics.near_auroc,
        near_boundary_test_sample_count=(
            classification_metrics.near_sample_count
        ),
        grid_collision_accuracy=float(
            np.mean(grid_collision_labels == ground_truth_collision_map)
        ),
        parameter_count=sum(
            parameter.numel() for parameter in model.parameters()
        ),
    )


def _train_and_evaluate_model(
    model: nn.Module,
    *,
    training_joint_angles: NDArray[np.float64],
    training_distances: NDArray[np.float64],
    validation_joint_angles: NDArray[np.float64],
    validation_distances: NDArray[np.float64],
    test_joint_angles: NDArray[np.float64],
    test_distances: NDArray[np.float64],
    joint_angle_values: NDArray[np.float64],
    ground_truth_collision_map: NDArray[np.bool_],
    settings: ComparisonSettings,
    device: torch.device,
) -> TrainedModelResult:
    """공통 데이터와 조건으로 한 모델을 학습하고 평가한다."""
    history = train_model(
        model=model,
        joint_angles=training_joint_angles,
        target_distances=training_distances,
        validation_joint_angles=validation_joint_angles,
        validation_target_distances=validation_distances,
        epochs=settings.epochs,
        batch_size=settings.batch_size,
        learning_rate=settings.learning_rate,
        device=device,
        seed=settings.random_seed,
    )
    test_predictions = _predict_distances(
        model,
        test_joint_angles,
        device=device,
        batch_size=settings.inference_batch_size,
    )
    grid_predictions = _predict_distance_map(
        model,
        joint_angle_values,
        device=device,
        batch_size=settings.inference_batch_size,
    )
    metrics = _calculate_model_metrics(
        model=model,
        history=history,
        test_predictions=test_predictions,
        test_distances=test_distances,
        grid_predictions=grid_predictions,
        ground_truth_collision_map=ground_truth_collision_map,
        near_boundary_distance=settings.near_boundary_distance,
    )

    return TrainedModelResult(
        model=model,
        history=history,
        test_predictions=test_predictions,
        grid_predictions=grid_predictions,
        metrics=metrics,
    )


def _save_model(
    path: Path,
    result: TrainedModelResult,
    *,
    model_name: str,
    link_lengths: NDArray[np.float64],
    settings: ComparisonSettings,
) -> None:
    """모델 가중치와 재구성에 필요한 설정을 저장한다."""
    result.model.to("cpu")
    torch.save(
        {
            "model_name": model_name,
            "model_state_dict": result.model.state_dict(),
            "link_lengths": link_lengths.tolist(),
            "hidden_dimensions": settings.hidden_dimensions,
            "random_seed": settings.random_seed,
            "best_epoch": result.metrics.best_epoch,
            "best_validation_mse": result.metrics.best_validation_mse,
        },
        path,
    )


def _save_comparison_results(
    output_directory: Path,
    result: RepresentationComparisonResult,
    *,
    link_lengths: NDArray[np.float64],
    settings: ComparisonSettings,
) -> None:
    """공유 데이터, 모델, 예측과 수치 비교 결과를 저장한다."""
    output_directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_directory / "training_dataset.npz",
        joint_angles=result.training_joint_angles,
        distances=result.training_distances,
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
    np.savez_compressed(
        output_directory / "training_histories.npz",
        joint_nn_training_losses=result.joint_nn.history.training_losses,
        joint_nn_validation_losses=result.joint_nn.history.validation_losses,
        se2_nn_training_losses=result.se2_nn.history.training_losses,
        se2_nn_validation_losses=result.se2_nn.history.validation_losses,
    )
    np.savez_compressed(
        output_directory / "test_predictions.npz",
        ground_truth=result.test_distances,
        joint_nn=result.joint_nn.test_predictions,
        se2_nn=result.se2_nn.test_predictions,
    )
    np.savez_compressed(
        output_directory / "grid_predictions.npz",
        joint_angle_values=result.joint_angle_values,
        ground_truth_collision_map=result.ground_truth_collision_map,
        joint_nn=result.joint_nn.grid_predictions,
        se2_nn=result.se2_nn.grid_predictions,
    )
    _save_model(
        output_directory / "joint_nn.pt",
        result.joint_nn,
        model_name="JointNN",
        link_lengths=link_lengths,
        settings=settings,
    )
    _save_model(
        output_directory / "se2_nn.pt",
        result.se2_nn,
        model_name="SE2NN",
        link_lengths=link_lengths,
        settings=settings,
    )

    metrics_payload = {
        "settings": asdict(settings),
        "joint_nn": asdict(result.joint_nn.metrics),
        "se2_nn": asdict(result.se2_nn.metrics),
    }
    with (output_directory / "comparison_metrics.json").open(
        "w",
        encoding="utf-8",
    ) as metrics_file:
        json.dump(metrics_payload, metrics_file, indent=2, ensure_ascii=False)
        metrics_file.write("\n")


def run_representation_comparison(
    *,
    settings: ComparisonSettings = ComparisonSettings(),
    output_directory: Path = OUTPUT_DIRECTORY,
    device: str | torch.device | None = None,
) -> RepresentationComparisonResult:
    """공유 uniform 데이터로 JointNN과 SE2NN을 학습하고 결과를 저장한다."""
    link_lengths = np.array([1.0, 0.8])
    obstacles = [
        CircleObstacle(center=(-0.25, -1.0), radius=0.5),
        CircleObstacle(center=(0.5, 1.0), radius=0.25),
    ]
    training_device = (
        _select_training_device() if device is None else torch.device(device)
    )

    training_joint_angles, training_distances = (
        generate_uniform_planar_2r_dataset(
            num_samples=settings.number_of_training_samples,
            link_lengths=link_lengths,
            obstacles=obstacles,
            seed=settings.random_seed,
        )
    )
    validation_joint_angles, validation_distances = (
        generate_uniform_planar_2r_dataset(
            num_samples=settings.number_of_validation_samples,
            link_lengths=link_lengths,
            obstacles=obstacles,
            seed=settings.validation_random_seed,
        )
    )
    test_joint_angles, test_distances = generate_uniform_planar_2r_dataset(
        num_samples=settings.number_of_test_samples,
        link_lengths=link_lengths,
        obstacles=obstacles,
        seed=settings.test_random_seed,
    )

    joint_angle_values = np.linspace(
        0.0,
        2.0 * np.pi,
        settings.grid_point_count,
    )
    ground_truth_masks = compute_obstacle_collision_masks(
        q1_values=joint_angle_values,
        q2_values=joint_angle_values,
        link_lengths=link_lengths,
        obstacles=obstacles,
    )
    ground_truth_collision_map = np.any(ground_truth_masks, axis=0)

    torch.manual_seed(settings.random_seed)
    joint_nn_model = JointNN(
        input_dimension=2,
        hidden_dimensions=settings.hidden_dimensions,
    )
    joint_nn_result = _train_and_evaluate_model(
        joint_nn_model,
        training_joint_angles=training_joint_angles,
        training_distances=training_distances,
        validation_joint_angles=validation_joint_angles,
        validation_distances=validation_distances,
        test_joint_angles=test_joint_angles,
        test_distances=test_distances,
        joint_angle_values=joint_angle_values,
        ground_truth_collision_map=ground_truth_collision_map,
        settings=settings,
        device=training_device,
    )

    torch.manual_seed(settings.random_seed)
    se2_nn_model = SE2NN(
        link_lengths=link_lengths,
        hidden_dimensions=settings.hidden_dimensions,
    )
    se2_nn_result = _train_and_evaluate_model(
        se2_nn_model,
        training_joint_angles=training_joint_angles,
        training_distances=training_distances,
        validation_joint_angles=validation_joint_angles,
        validation_distances=validation_distances,
        test_joint_angles=test_joint_angles,
        test_distances=test_distances,
        joint_angle_values=joint_angle_values,
        ground_truth_collision_map=ground_truth_collision_map,
        settings=settings,
        device=training_device,
    )

    result = RepresentationComparisonResult(
        training_joint_angles=training_joint_angles,
        training_distances=training_distances,
        validation_joint_angles=validation_joint_angles,
        validation_distances=validation_distances,
        test_joint_angles=test_joint_angles,
        test_distances=test_distances,
        joint_angle_values=joint_angle_values,
        ground_truth_collision_map=ground_truth_collision_map,
        joint_nn=joint_nn_result,
        se2_nn=se2_nn_result,
    )
    _save_comparison_results(
        output_directory,
        result,
        link_lengths=link_lengths,
        settings=settings,
    )

    return result


def _print_metrics(name: str, metrics: ModelMetrics) -> None:
    """한 모델의 핵심 비교 결과를 읽기 쉬운 한 줄로 출력한다."""
    print(
        f"{name}: test MSE={metrics.test_mse:.8f}, "
        f"accuracy={metrics.test_collision_accuracy:.4%}, "
        f"AUROC={metrics.test_collision_auroc:.6f}, "
        f"near accuracy={metrics.near_boundary_test_accuracy:.4%}, "
        f"near AUROC={metrics.near_boundary_test_auroc:.6f}, "
        f"grid accuracy={metrics.grid_collision_accuracy:.4%}"
    )


def main() -> None:
    """기본 설정으로 표현 비교 실험을 실행하고 핵심 결과를 출력한다."""
    device = _select_training_device()
    print(f"training device: {device}")
    result = run_representation_comparison(device=device)
    _print_metrics("JointNN", result.joint_nn.metrics)
    _print_metrics("SE2NN", result.se2_nn.metrics)
    print(f"outputs: {OUTPUT_DIRECTORY}")


if __name__ == "__main__":
    main()
