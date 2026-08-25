"""거리 회귀 모델을 MSE로 학습하는 supervised training."""

import math

import torch
from numpy.typing import ArrayLike
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset


def _validated_positive_integer(value: int, name: str) -> int:
    """학습 횟수나 batch 크기가 양의 정수인지 검사한다."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value <= 0:
        raise ValueError(f"{name} must be positive")

    return value


def _as_training_tensors(
    joint_angles: ArrayLike | Tensor,
    target_distances: ArrayLike | Tensor,
) -> tuple[Tensor, Tensor]:
    """입력과 정답을 형태가 일치하는 float32 tensor로 변환한다."""
    joint_tensor = torch.as_tensor(joint_angles, dtype=torch.float32)
    target_tensor = torch.as_tensor(target_distances, dtype=torch.float32)

    if joint_tensor.ndim != 2:
        raise ValueError("joint_angles must have shape (number_of_samples, input_dimension)")
    if target_tensor.ndim != 2 or target_tensor.shape[1] != 1:
        raise ValueError("target_distances must have shape (number_of_samples, 1)")
    if joint_tensor.shape[0] == 0:
        raise ValueError("training data must contain at least one sample")
    if joint_tensor.shape[0] != target_tensor.shape[0]:
        raise ValueError("joint_angles and target_distances must have the same rows")
    if not bool(torch.all(torch.isfinite(joint_tensor))):
        raise ValueError("joint_angles must contain only finite values")
    if not bool(torch.all(torch.isfinite(target_tensor))):
        raise ValueError("target_distances must contain only finite values")

    return joint_tensor, target_tensor


def train_model(
    model: nn.Module,
    joint_angles: ArrayLike | Tensor,
    target_distances: ArrayLike | Tensor,
    *,
    epochs: int = 100,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    device: str | torch.device = "cpu",
    shuffle: bool = True,
    seed: int | None = 0,
) -> list[float]:
    """JointNN을 학습하고 epoch별 평균 MSE loss를 반환한다."""
    epoch_count = _validated_positive_integer(epochs, "epochs")
    validated_batch_size = _validated_positive_integer(batch_size, "batch_size")
    validated_learning_rate = float(learning_rate)
    if not math.isfinite(validated_learning_rate) or validated_learning_rate <= 0.0:
        raise ValueError("learning_rate must be a positive finite value")

    joint_tensor, target_tensor = _as_training_tensors(
        joint_angles,
        target_distances,
    )
    dataset = TensorDataset(joint_tensor, target_tensor)
    generator = None
    if seed is not None:
        generator = torch.Generator().manual_seed(seed)
    data_loader = DataLoader(
        dataset,
        batch_size=validated_batch_size,
        shuffle=shuffle,
        generator=generator,
    )

    training_device = torch.device(device)
    model.to(training_device)
    loss_function = nn.MSELoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=validated_learning_rate,
    )
    loss_history: list[float] = []

    model.train()
    for _ in range(epoch_count):
        total_squared_error = 0.0

        for batch_joint_angles, batch_target_distances in data_loader:
            batch_joint_angles = batch_joint_angles.to(training_device)
            batch_target_distances = batch_target_distances.to(training_device)

            optimizer.zero_grad()
            predicted_distances = model(batch_joint_angles)
            if predicted_distances.shape != batch_target_distances.shape:
                raise ValueError("model output shape must match target_distances shape")

            loss = loss_function(predicted_distances, batch_target_distances)
            loss.backward()
            optimizer.step()

            total_squared_error += loss.item() * batch_joint_angles.shape[0]

        mean_squared_error = total_squared_error / len(dataset)
        loss_history.append(mean_squared_error)

    return loss_history
