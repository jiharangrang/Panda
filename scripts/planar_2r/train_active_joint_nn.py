"""2R JointNN을 논문의 경계 sampling active learning으로 학습한다."""

import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.figure import Figure
from torch import Tensor, nn

from snu_alcd.active_learning.trainer import run_active_learning_step
from snu_alcd.collision.planar_circle import CircleObstacle
from snu_alcd.configuration_space.planar_2r import (
    compute_obstacle_collision_masks,
)
from snu_alcd.data.planar_2r import (
    DEFAULT_JOINT_LIMITS,
    calculate_planar_2r_distances,
    generate_uniform_planar_2r_dataset,
)
from snu_alcd.models.joint_nn import DEFAULT_HIDDEN_DIMENSIONS, JointNN
from snu_alcd.training.supervised import train_model
from snu_alcd.visualization.planar_active_learning import (
    PlanarActiveLearningSnapshot,
    plot_active_learning_accuracy,
    plot_active_learning_progress,
    plot_boundary_sampling_density,
)


NUMBER_OF_TRAINING_SAMPLES = 500
NUMBER_OF_VALIDATION_SAMPLES = 2_000
NUMBER_OF_ACTIVE_ITERATIONS = 50
NUMBER_OF_NEW_SAMPLES = 50

INITIAL_EPOCHS = 500
EPOCHS_PER_ACTIVE_ITERATION = 100
BATCH_SIZE = 500
LEARNING_RATE = 5e-4

BOUNDARY_SCALE = 0.1
PROPOSAL_SCALE = 0.05
MINIMUM_UNIFORM_VALUE = 0.8
MCMC_STEPS = 1_000

GRID_POINT_COUNT = 361
INFERENCE_BATCH_SIZE = 8192
NEAR_BOUNDARY_DISTANCE = 0.05
SNAPSHOT_ITERATIONS = (0, 20, 50)

RANDOM_SEED = 0
VALIDATION_RANDOM_SEED = 1
SAMPLING_SEED_OFFSET = 1_000
REPLACEMENT_SEED_OFFSET = 2_000
TRAINING_SEED_OFFSET = 3_000

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIRECTORY = PROJECT_ROOT / "outputs" / "stage5_active_learning"


@dataclass(frozen=True)
class IterationMetrics:
    """한 active iteration의 validation 성능과 학습 데이터 분포."""

    validation_loss: float
    collision_accuracy: float
    near_boundary_accuracy: float
    near_boundary_ratio: float


def _select_training_device() -> torch.device:
    """사용 가능한 CUDA, MPS, CPU 중 학습 장치를 선택한다."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _predict_distances(
    model: nn.Module,
    joint_angles: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    """주어진 관절각들의 JointNN 거리 예측을 batch 단위로 계산한다."""
    joint_angle_tensor = torch.as_tensor(joint_angles, dtype=torch.float32)
    prediction_batches: list[Tensor] = []
    was_training = model.training
    model.eval()

    with torch.no_grad():
        for start_index in range(0, joint_angle_tensor.shape[0], INFERENCE_BATCH_SIZE):
            end_index = start_index + INFERENCE_BATCH_SIZE
            batch = joint_angle_tensor[start_index:end_index].to(device)
            prediction_batches.append(model(batch).cpu())

    if was_training:
        model.train()

    return torch.cat(prediction_batches).numpy()


def _predict_distance_map(
    model: nn.Module,
    joint_angle_values: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    """JointNN을 2R 관절각 격자 전체에서 평가해 거리 지도로 만든다."""
    q1_grid, q2_grid = np.meshgrid(joint_angle_values, joint_angle_values)
    joint_angle_grid = np.column_stack((q1_grid.ravel(), q2_grid.ravel()))
    predicted_distances = _predict_distances(
        model=model,
        joint_angles=joint_angle_grid,
        device=device,
    )
    return predicted_distances.reshape(
        joint_angle_values.size,
        joint_angle_values.size,
    )


def _calculate_iteration_metrics(
    model: nn.Module,
    training_distances: np.ndarray,
    validation_joint_angles: np.ndarray,
    validation_distances: np.ndarray,
    device: torch.device,
) -> IterationMetrics:
    """고정 validation 성능과 현재 학습 데이터의 경계 비율을 계산한다."""
    validation_predictions = _predict_distances(
        model=model,
        joint_angles=validation_joint_angles,
        device=device,
    )
    validation_loss = float(
        np.mean(np.square(validation_predictions - validation_distances))
    )
    collision_accuracy = float(
        np.mean(
            (validation_predictions <= 0.0)
            == (validation_distances <= 0.0)
        )
    )
    near_boundary_mask = (
        np.abs(validation_distances[:, 0]) <= NEAR_BOUNDARY_DISTANCE
    )
    if not np.any(near_boundary_mask):
        raise RuntimeError("validation data must contain near-boundary samples")
    near_boundary_accuracy = float(
        np.mean(
            (validation_predictions[near_boundary_mask] <= 0.0)
            == (validation_distances[near_boundary_mask] <= 0.0)
        )
    )
    near_boundary_ratio = float(
        np.mean(np.abs(training_distances[:, 0]) <= NEAR_BOUNDARY_DISTANCE)
    )

    return IterationMetrics(
        validation_loss=validation_loss,
        collision_accuracy=collision_accuracy,
        near_boundary_accuracy=near_boundary_accuracy,
        near_boundary_ratio=near_boundary_ratio,
    )


def _create_snapshot(
    iteration: int,
    model: nn.Module,
    training_joint_angles: np.ndarray,
    training_distances: np.ndarray,
    joint_angle_values: np.ndarray,
    device: torch.device,
) -> PlanarActiveLearningSnapshot:
    """현재 데이터와 격자 예측을 복사해 시각화 snapshot을 만든다."""
    predicted_distance_map = _predict_distance_map(
        model=model,
        joint_angle_values=joint_angle_values,
        device=device,
    )
    return PlanarActiveLearningSnapshot(
        iteration=iteration,
        training_joint_angles=training_joint_angles.copy(),
        training_distances=training_distances.copy(),
        predicted_distance_map=predicted_distance_map,
    )


def _print_iteration_metrics(
    iteration: int,
    metrics: IterationMetrics,
) -> None:
    """긴 실행 중 진행 상태와 핵심 성능을 한 줄로 출력한다."""
    print(
        f"active iteration {iteration:>2}/{NUMBER_OF_ACTIVE_ITERATIONS} | "
        f"near ratio {metrics.near_boundary_ratio:.2%} | "
        f"validation MSE {metrics.validation_loss:.6f} | "
        f"accuracy {metrics.collision_accuracy:.2%} | "
        f"near accuracy {metrics.near_boundary_accuracy:.2%}",
        flush=True,
    )


def _save_results(
    model: nn.Module,
    initial_training_joint_angles: np.ndarray,
    initial_training_distances: np.ndarray,
    final_training_joint_angles: np.ndarray,
    final_training_distances: np.ndarray,
    validation_joint_angles: np.ndarray,
    validation_distances: np.ndarray,
    iterations: np.ndarray,
    validation_losses: np.ndarray,
    collision_accuracies: np.ndarray,
    near_boundary_accuracies: np.ndarray,
    near_boundary_ratios: np.ndarray,
    best_epochs: np.ndarray,
    snapshots: list[PlanarActiveLearningSnapshot],
    density_figure: Figure,
    progress_figure: Figure,
    accuracy_figure: Figure,
) -> None:
    """데이터, 지표, snapshot, 최종 모델과 그래프를 저장한다."""
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUTPUT_DIRECTORY / "initial_training_dataset.npz",
        joint_angles=initial_training_joint_angles,
        distances=initial_training_distances,
    )
    np.savez_compressed(
        OUTPUT_DIRECTORY / "final_training_dataset.npz",
        joint_angles=final_training_joint_angles,
        distances=final_training_distances,
    )
    np.savez_compressed(
        OUTPUT_DIRECTORY / "validation_dataset.npz",
        joint_angles=validation_joint_angles,
        distances=validation_distances,
    )
    np.savez_compressed(
        OUTPUT_DIRECTORY / "active_learning_metrics.npz",
        iterations=iterations,
        validation_losses=validation_losses,
        collision_accuracies=collision_accuracies,
        near_boundary_accuracies=near_boundary_accuracies,
        near_boundary_ratios=near_boundary_ratios,
        best_epochs=best_epochs,
    )
    for snapshot in snapshots:
        np.savez_compressed(
            OUTPUT_DIRECTORY / f"snapshot_iteration_{snapshot.iteration}.npz",
            joint_angles=np.asarray(snapshot.training_joint_angles),
            distances=np.asarray(snapshot.training_distances),
            predicted_distance_map=np.asarray(snapshot.predicted_distance_map),
        )

    model.to("cpu")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_dimension": 2,
            "hidden_dimensions": DEFAULT_HIDDEN_DIMENSIONS,
            "number_of_active_iterations": NUMBER_OF_ACTIVE_ITERATIONS,
            "number_of_new_samples": NUMBER_OF_NEW_SAMPLES,
            "initial_epochs": INITIAL_EPOCHS,
            "epochs_per_active_iteration": EPOCHS_PER_ACTIVE_ITERATION,
            "learning_rate": LEARNING_RATE,
            "sigma_e": BOUNDARY_SCALE,
            "proposal_scale": PROPOSAL_SCALE,
            "minimum_uniform_value": MINIMUM_UNIFORM_VALUE,
            "mcmc_steps": MCMC_STEPS,
            "random_seed": RANDOM_SEED,
            "validation_random_seed": VALIDATION_RANDOM_SEED,
        },
        OUTPUT_DIRECTORY / "active_joint_nn.pt",
    )
    density_figure.savefig(
        OUTPUT_DIRECTORY / "initial_boundary_density.png",
        dpi=160,
    )
    progress_figure.savefig(
        OUTPUT_DIRECTORY / "active_learning_progress.png",
        dpi=160,
    )
    accuracy_figure.savefig(
        OUTPUT_DIRECTORY / "active_learning_accuracy.png",
        dpi=160,
    )


def main() -> None:
    """초기 uniform 학습부터 active learning 50회와 저장까지 실행한다."""
    start_time = time.perf_counter()
    link_lengths = np.array([1.0, 0.8])
    obstacles = [
        CircleObstacle(center=(-0.25, -1.0), radius=0.5),
        CircleObstacle(center=(0.5, 1.0), radius=0.25),
    ]
    training_device = _select_training_device()
    print(f"training device: {training_device}", flush=True)

    training_joint_angles, training_distances = (
        generate_uniform_planar_2r_dataset(
            num_samples=NUMBER_OF_TRAINING_SAMPLES,
            link_lengths=link_lengths,
            obstacles=obstacles,
            seed=RANDOM_SEED,
        )
    )
    validation_joint_angles, validation_distances = (
        generate_uniform_planar_2r_dataset(
            num_samples=NUMBER_OF_VALIDATION_SAMPLES,
            link_lengths=link_lengths,
            obstacles=obstacles,
            seed=VALIDATION_RANDOM_SEED,
        )
    )
    initial_training_joint_angles = training_joint_angles.copy()
    initial_training_distances = training_distances.copy()

    def ground_truth_distance_function(joint_angles: np.ndarray) -> np.ndarray:
        """현재 2R 환경의 정확한 batch signed distance를 반환한다."""
        return calculate_planar_2r_distances(
            joint_angles=joint_angles,
            link_lengths=link_lengths,
            obstacles=obstacles,
        )

    torch.manual_seed(RANDOM_SEED)
    model = JointNN(input_dimension=2)
    initial_training_history = train_model(
        model=model,
        joint_angles=training_joint_angles,
        target_distances=training_distances,
        validation_joint_angles=validation_joint_angles,
        validation_target_distances=validation_distances,
        epochs=INITIAL_EPOCHS,
        batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        device=training_device,
        seed=RANDOM_SEED,
    )

    joint_angle_values = np.linspace(0.0, 2.0 * np.pi, GRID_POINT_COUNT)
    ground_truth_masks = compute_obstacle_collision_masks(
        q1_values=joint_angle_values,
        q2_values=joint_angle_values,
        link_lengths=link_lengths,
        obstacles=obstacles,
    )
    ground_truth_collision_map = np.any(ground_truth_masks, axis=0)

    iterations: list[int] = [0]
    initial_metrics = _calculate_iteration_metrics(
        model=model,
        training_distances=training_distances,
        validation_joint_angles=validation_joint_angles,
        validation_distances=validation_distances,
        device=training_device,
    )
    validation_losses = [initial_metrics.validation_loss]
    collision_accuracies = [initial_metrics.collision_accuracy]
    near_boundary_accuracies = [initial_metrics.near_boundary_accuracy]
    near_boundary_ratios = [initial_metrics.near_boundary_ratio]
    best_epochs = [int(initial_training_history.best_epoch)]
    initial_snapshot = _create_snapshot(
        iteration=0,
        model=model,
        training_joint_angles=training_joint_angles,
        training_distances=training_distances,
        joint_angle_values=joint_angle_values,
        device=training_device,
    )
    snapshots = [initial_snapshot]
    _print_iteration_metrics(0, initial_metrics)

    density_figure, _ = plot_boundary_sampling_density(
        q1_values=joint_angle_values,
        q2_values=joint_angle_values,
        predicted_distance_map=initial_snapshot.predicted_distance_map,
        sigma_e=BOUNDARY_SCALE,
    )

    for active_iteration in range(1, NUMBER_OF_ACTIVE_ITERATIONS + 1):
        step_result = run_active_learning_step(
            model=model,
            joint_angles=training_joint_angles,
            distances=training_distances,
            validation_joint_angles=validation_joint_angles,
            validation_distances=validation_distances,
            ground_truth_distance_function=ground_truth_distance_function,
            joint_limits=DEFAULT_JOINT_LIMITS,
            number_of_new_samples=NUMBER_OF_NEW_SAMPLES,
            sigma_e=BOUNDARY_SCALE,
            proposal_scale=PROPOSAL_SCALE,
            minimum_uniform_value=MINIMUM_UNIFORM_VALUE,
            maximum_steps=MCMC_STEPS,
            periodic_joints=(True, True),
            epochs=EPOCHS_PER_ACTIVE_ITERATION,
            batch_size=BATCH_SIZE,
            learning_rate=LEARNING_RATE,
            device=training_device,
            sampling_seed=SAMPLING_SEED_OFFSET + active_iteration,
            replacement_seed=REPLACEMENT_SEED_OFFSET + active_iteration,
            training_seed=TRAINING_SEED_OFFSET + active_iteration,
        )
        training_joint_angles = step_result.updated_joint_angles
        training_distances = step_result.updated_distances
        metrics = _calculate_iteration_metrics(
            model=model,
            training_distances=training_distances,
            validation_joint_angles=validation_joint_angles,
            validation_distances=validation_distances,
            device=training_device,
        )
        iterations.append(active_iteration)
        validation_losses.append(metrics.validation_loss)
        collision_accuracies.append(metrics.collision_accuracy)
        near_boundary_accuracies.append(metrics.near_boundary_accuracy)
        near_boundary_ratios.append(metrics.near_boundary_ratio)
        best_epochs.append(int(step_result.training_history.best_epoch))
        _print_iteration_metrics(active_iteration, metrics)

        if active_iteration in SNAPSHOT_ITERATIONS:
            snapshots.append(
                _create_snapshot(
                    iteration=active_iteration,
                    model=model,
                    training_joint_angles=training_joint_angles,
                    training_distances=training_distances,
                    joint_angle_values=joint_angle_values,
                    device=training_device,
                )
            )

    iteration_array = np.asarray(iterations, dtype=int)
    validation_loss_array = np.asarray(validation_losses, dtype=float)
    collision_accuracy_array = np.asarray(collision_accuracies, dtype=float)
    near_accuracy_array = np.asarray(near_boundary_accuracies, dtype=float)
    near_ratio_array = np.asarray(near_boundary_ratios, dtype=float)
    best_epoch_array = np.asarray(best_epochs, dtype=int)

    progress_figure, _ = plot_active_learning_progress(
        q1_values=joint_angle_values,
        q2_values=joint_angle_values,
        ground_truth_collision_map=ground_truth_collision_map,
        snapshots=snapshots,
        near_boundary_iterations=iteration_array,
        near_boundary_ratios=near_ratio_array,
    )
    accuracy_figure, _ = plot_active_learning_accuracy(
        iterations=iteration_array,
        collision_accuracies=collision_accuracy_array,
        near_boundary_accuracies=near_accuracy_array,
    )
    _save_results(
        model=model,
        initial_training_joint_angles=initial_training_joint_angles,
        initial_training_distances=initial_training_distances,
        final_training_joint_angles=training_joint_angles,
        final_training_distances=training_distances,
        validation_joint_angles=validation_joint_angles,
        validation_distances=validation_distances,
        iterations=iteration_array,
        validation_losses=validation_loss_array,
        collision_accuracies=collision_accuracy_array,
        near_boundary_accuracies=near_accuracy_array,
        near_boundary_ratios=near_ratio_array,
        best_epochs=best_epoch_array,
        snapshots=snapshots,
        density_figure=density_figure,
        progress_figure=progress_figure,
        accuracy_figure=accuracy_figure,
    )

    elapsed_seconds = time.perf_counter() - start_time
    print(f"elapsed time: {elapsed_seconds:.1f} seconds", flush=True)
    print(f"outputs: {OUTPUT_DIRECTORY}", flush=True)
    plt.show()


if __name__ == "__main__":
    main()
