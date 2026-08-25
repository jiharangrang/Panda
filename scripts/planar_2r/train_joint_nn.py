"""Uniform 데이터로 2R JointNN을 학습하고 결과를 저장한다."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import Tensor, nn

from snu_alcd.collision.planar_circle import CircleObstacle
from snu_alcd.configuration_space.planar_2r import (
    compute_obstacle_collision_masks,
)
from snu_alcd.data.planar_2r import generate_uniform_planar_2r_dataset
from snu_alcd.models.joint_nn import DEFAULT_HIDDEN_DIMENSIONS, JointNN
from snu_alcd.training.supervised import train_model
from snu_alcd.visualization.planar_learning import (
    plot_planar_learning_result,
    plot_training_loss,
)


NUMBER_OF_TRAINING_SAMPLES = 500
NUMBER_OF_VALIDATION_SAMPLES = 2_000
NUMBER_OF_EPOCHS = 500
BATCH_SIZE = 500
LEARNING_RATE = 5e-4
GRID_POINT_COUNT = 361
INFERENCE_BATCH_SIZE = 8192
RANDOM_SEED = 0
VALIDATION_RANDOM_SEED = 1
NEAR_BOUNDARY_DISTANCE = 0.05

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIRECTORY = PROJECT_ROOT / "outputs" / "stage4_joint_nn"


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
    """주어진 관절각들의 JointNN 예측을 batch 단위로 계산한다."""
    joint_angle_tensor = torch.as_tensor(joint_angles, dtype=torch.float32)
    prediction_batches: list[Tensor] = []

    model.eval()
    with torch.no_grad():
        for start_index in range(0, joint_angle_tensor.shape[0], INFERENCE_BATCH_SIZE):
            end_index = start_index + INFERENCE_BATCH_SIZE
            batch = joint_angle_tensor[start_index:end_index].to(device)
            prediction_batches.append(model(batch).cpu())

    return torch.cat(prediction_batches).numpy()


def _predict_distance_map(
    model: nn.Module,
    q1_values: np.ndarray,
    q2_values: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    """관절각 격자 전체의 JointNN 예측을 거리 지도로 만든다."""
    q1_grid, q2_grid = np.meshgrid(q1_values, q2_values)
    joint_angle_grid = np.column_stack((q1_grid.ravel(), q2_grid.ravel()))
    predicted_distances = _predict_distances(
        model=model,
        joint_angles=joint_angle_grid,
        device=device,
    )
    return predicted_distances.reshape(q2_values.size, q1_values.size)


def main() -> None:
    """데이터 생성부터 학습, 평가, 결과 저장까지 순서대로 실행한다."""
    link_lengths = np.array([1.0, 0.8])
    obstacle_a = CircleObstacle(center=(-0.25, -1.0), radius=0.5)
    obstacle_b = CircleObstacle(center=(0.5, 1.0), radius=0.25)
    obstacles = [obstacle_a, obstacle_b]
    training_device = _select_training_device()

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

    torch.manual_seed(RANDOM_SEED)
    model = JointNN(input_dimension=2)
    training_history = train_model(
        model=model,
        joint_angles=training_joint_angles,
        target_distances=training_distances,
        validation_joint_angles=validation_joint_angles,
        validation_target_distances=validation_distances,
        epochs=NUMBER_OF_EPOCHS,
        batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        device=training_device,
        seed=RANDOM_SEED,
    )
    validation_predictions = _predict_distances(
        model=model,
        joint_angles=validation_joint_angles,
        device=training_device,
    )
    validation_collision_accuracy = float(
        np.mean(
            (validation_predictions <= 0.0)
            == (validation_distances <= 0.0)
        )
    )
    near_boundary_mask = (
        np.abs(validation_distances[:, 0]) <= NEAR_BOUNDARY_DISTANCE
    )
    near_boundary_collision_accuracy = float(
        np.mean(
            (validation_predictions[near_boundary_mask] <= 0.0)
            == (validation_distances[near_boundary_mask] <= 0.0)
        )
    )

    joint_angle_values = np.linspace(0.0, 2.0 * np.pi, GRID_POINT_COUNT)
    ground_truth_masks = compute_obstacle_collision_masks(
        q1_values=joint_angle_values,
        q2_values=joint_angle_values,
        link_lengths=link_lengths,
        obstacles=obstacles,
    )
    ground_truth_collision_map = np.any(ground_truth_masks, axis=0)
    predicted_distance_map = _predict_distance_map(
        model=model,
        q1_values=joint_angle_values,
        q2_values=joint_angle_values,
        device=training_device,
    )
    predicted_collision_map = predicted_distance_map <= 0.0
    grid_collision_accuracy = float(
        np.mean(predicted_collision_map == ground_truth_collision_map)
    )

    loss_figure, _ = plot_training_loss(
        training_history.training_losses,
        training_history.validation_losses,
    )
    boundary_figure, _ = plot_planar_learning_result(
        q1_values=joint_angle_values,
        q2_values=joint_angle_values,
        ground_truth_collision_map=ground_truth_collision_map,
        predicted_distance_map=predicted_distance_map,
        training_joint_angles=training_joint_angles,
    )

    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUTPUT_DIRECTORY / "training_dataset.npz",
        joint_angles=training_joint_angles,
        distances=training_distances,
    )
    np.savez_compressed(
        OUTPUT_DIRECTORY / "validation_dataset.npz",
        joint_angles=validation_joint_angles,
        distances=validation_distances,
    )
    model.to("cpu")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_dimension": 2,
            "hidden_dimensions": DEFAULT_HIDDEN_DIMENSIONS,
            "random_seed": RANDOM_SEED,
            "validation_random_seed": VALIDATION_RANDOM_SEED,
            "best_epoch": training_history.best_epoch,
            "best_validation_loss": training_history.best_validation_loss,
        },
        OUTPUT_DIRECTORY / "joint_nn.pt",
    )
    loss_figure.savefig(
        OUTPUT_DIRECTORY / "loss_curve.png",
        dpi=160,
    )
    boundary_figure.savefig(
        OUTPUT_DIRECTORY / "collision_boundary.png",
        dpi=160,
    )

    print(f"training device: {training_device}")
    print(f"training inputs: {training_joint_angles.shape}")
    print(f"training targets: {training_distances.shape}")
    print(f"validation inputs: {validation_joint_angles.shape}")
    print(f"validation targets: {validation_distances.shape}")
    print(f"best epoch: {training_history.best_epoch}")
    print(f"best validation MSE: {training_history.best_validation_loss:.8f}")
    print(f"validation collision accuracy: {validation_collision_accuracy:.4%}")
    print(f"near-boundary validation samples: {np.sum(near_boundary_mask)}")
    print(
        "near-boundary collision accuracy: "
        f"{near_boundary_collision_accuracy:.4%}"
    )
    print(f"grid collision accuracy: {grid_collision_accuracy:.4%}")
    print(f"outputs: {OUTPUT_DIRECTORY}")

    plt.show()


if __name__ == "__main__":
    main()
