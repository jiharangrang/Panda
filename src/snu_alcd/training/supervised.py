"""거리 회귀 모델을 MSE로 학습하는 supervised training."""

import math
from dataclasses import dataclass

import torch
from numpy.typing import ArrayLike
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset


@dataclass(frozen=True)
class TrainingHistory:
    """Epoch별 loss와 validation 기준 best model 정보를 저장한다."""

    training_losses: list[float]
    validation_losses: list[float]
    best_epoch: int | None
    best_validation_loss: float | None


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
        raise ValueError(
            "joint_angles must have shape (number_of_samples, input_dimension)"
        )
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


def _evaluate_mean_squared_error(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
) -> float:
    """가중치를 수정하지 않고 주어진 데이터의 평균 MSE를 계산한다."""
    was_training = model.training
    model.eval()
    loss_function = nn.MSELoss()
    total_squared_error = 0.0
    number_of_samples = 0

    with torch.no_grad():
        for batch_joint_angles, batch_target_distances in data_loader:
            batch_joint_angles = batch_joint_angles.to(device)
            batch_target_distances = batch_target_distances.to(device)
            predicted_distances = model(batch_joint_angles)
            if predicted_distances.shape != batch_target_distances.shape:
                raise ValueError(
                    "model output shape must match target_distances shape"
                )

            loss = loss_function(predicted_distances, batch_target_distances)
            total_squared_error += loss.item() * batch_joint_angles.shape[0]
            number_of_samples += batch_joint_angles.shape[0]

    if was_training:
        model.train()

    return total_squared_error / number_of_samples


def train_model(
    model: nn.Module,
    joint_angles: ArrayLike | Tensor,
    target_distances: ArrayLike | Tensor,
    *,
    validation_joint_angles: ArrayLike | Tensor | None = None,
    validation_target_distances: ArrayLike | Tensor | None = None,
    epochs: int = 100,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    device: str | torch.device = "cpu",
    shuffle: bool = True,
    seed: int | None = 0,
) -> TrainingHistory:
    """모델을 학습하고 validation 기준으로 가장 좋은 가중치를 복원한다."""
    epoch_count = _validated_positive_integer(epochs, "epochs")
    validated_batch_size = _validated_positive_integer(batch_size, "batch_size")
    validated_learning_rate = float(learning_rate)
    if not math.isfinite(validated_learning_rate) or validated_learning_rate <= 0.0:
        raise ValueError("learning_rate must be a positive finite value")

    joint_tensor, target_tensor = _as_training_tensors(
        joint_angles,
        target_distances,
    )
    training_dataset = TensorDataset(joint_tensor, target_tensor)
    generator = None
    if seed is not None:
        generator = torch.Generator().manual_seed(seed)
    data_loader = DataLoader(
        training_dataset,
        batch_size=validated_batch_size,
        shuffle=shuffle,
        generator=generator,
    )
    training_evaluation_loader = DataLoader(
        training_dataset,
        batch_size=validated_batch_size,
        shuffle=False,
    )

    has_validation_angles = validation_joint_angles is not None
    has_validation_targets = validation_target_distances is not None
    if has_validation_angles != has_validation_targets:
        raise ValueError(
            "validation_joint_angles and validation_target_distances "
            "must be provided together"
        )

    validation_loader = None
    if has_validation_angles and has_validation_targets:
        validation_joint_tensor, validation_target_tensor = _as_training_tensors(
            validation_joint_angles,
            validation_target_distances,
        )
        if validation_joint_tensor.shape[1] != joint_tensor.shape[1]:
            raise ValueError(
                "training and validation joint angles must have the same columns"
            )
        validation_loader = DataLoader(
            TensorDataset(validation_joint_tensor, validation_target_tensor),
            batch_size=validated_batch_size,
            shuffle=False,
        )

    training_device = torch.device(device)
    model.to(training_device)
    loss_function = nn.MSELoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=validated_learning_rate,
    )
    training_losses: list[float] = []
    validation_losses: list[float] = []
    best_epoch = None
    best_validation_loss = math.inf
    best_model_state: dict[str, Tensor] | None = None

    for epoch_index in range(epoch_count):
        model.train()
        for batch_joint_angles, batch_target_distances in data_loader:
            batch_joint_angles = batch_joint_angles.to(training_device)
            batch_target_distances = batch_target_distances.to(training_device)

            optimizer.zero_grad()
            predicted_distances = model(batch_joint_angles)
            if predicted_distances.shape != batch_target_distances.shape:
                raise ValueError(
                    "model output shape must match target_distances shape"
                )

            loss = loss_function(predicted_distances, batch_target_distances)
            loss.backward()
            optimizer.step()

        training_loss = _evaluate_mean_squared_error(
            model,
            training_evaluation_loader,
            training_device,
        )
        training_losses.append(training_loss)

        if validation_loader is not None:
            validation_loss = _evaluate_mean_squared_error(
                model,
                validation_loader,
                training_device,
            )
            validation_losses.append(validation_loss)

            if validation_loss < best_validation_loss:
                best_validation_loss = validation_loss
                best_epoch = epoch_index + 1
                best_model_state = {
                    name: parameter.detach().cpu().clone()
                    for name, parameter in model.state_dict().items()
                }

    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    return TrainingHistory(
        training_losses=training_losses,
        validation_losses=validation_losses,
        best_epoch=best_epoch,
        best_validation_loss=(
            best_validation_loss if best_model_state is not None else None
        ),
    )
