"""대용량 고정 데이터셋을 추가 평가 순회 없이 학습한다."""

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
from numpy.typing import ArrayLike
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset


@dataclass(frozen=True)
class FixedDatasetTrainingHistory:
    """고정 epoch 학습 중 관측한 batch 가중 평균 loss를 저장한다."""

    training_losses: list[float]
    optimizer_step_count: int


EpochEndCallback = Callable[[int, float], None]


def _validated_positive_integer(value: int, name: str) -> int:
    """학습 설정값이 bool이 아닌 양의 정수인지 검사한다."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value <= 0:
        raise ValueError(f"{name} must be positive")

    return value


def _validated_seed(seed: int | None) -> int | None:
    """재현용 seed가 None 또는 음이 아닌 정수인지 검사한다."""
    if seed is None:
        return None
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer or None")
    if seed < 0:
        raise ValueError("seed must be nonnegative")

    return seed


def _as_training_tensors(
    joint_angles: ArrayLike | Tensor,
    target_distances: ArrayLike | Tensor,
) -> tuple[Tensor, Tensor]:
    """고정 데이터셋을 형태가 검증된 CPU float32 tensor로 변환한다."""
    joint_tensor = torch.as_tensor(joint_angles, dtype=torch.float32)
    target_tensor = torch.as_tensor(target_distances, dtype=torch.float32)

    if joint_tensor.ndim != 2:
        raise ValueError(
            "joint_angles must have shape "
            "(number_of_samples, input_dimension)"
        )
    if target_tensor.ndim != 2 or target_tensor.shape[1] != 1:
        raise ValueError(
            "target_distances must have shape (number_of_samples, 1)"
        )
    if joint_tensor.shape[0] == 0:
        raise ValueError("training data must contain at least one sample")
    if joint_tensor.shape[0] != target_tensor.shape[0]:
        raise ValueError(
            "joint_angles and target_distances must have the same rows"
        )
    if not bool(torch.all(torch.isfinite(joint_tensor))):
        raise ValueError("joint_angles must contain only finite values")
    if not bool(torch.all(torch.isfinite(target_tensor))):
        raise ValueError("target_distances must contain only finite values")

    return joint_tensor, target_tensor


def train_fixed_dataset_model(
    model: nn.Module,
    joint_angles: ArrayLike | Tensor,
    target_distances: ArrayLike | Tensor,
    *,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    device: str | torch.device = "cpu",
    shuffle: bool = True,
    seed: int | None = 0,
    on_epoch_end: EpochEndCallback | None = None,
) -> FixedDatasetTrainingHistory:
    """고정 데이터셋을 MSE와 Adam으로 정해진 epoch만큼 학습한다.

    각 epoch의 loss는 해당 epoch에서 optimizer 업데이트 직전에 계산된
    batch MSE를 표본 수로 가중 평균한 값이다. epoch 종료 후 데이터셋
    전체를 다시 추론하지 않으므로 백만 단위 데이터에서도 불필요한
    평가 순회를 만들지 않는다. validation과 best-model 복원도 수행하지
    않으며, 함수가 끝났을 때 모델은 마지막 epoch의 가중치를 가진다.
    """
    epoch_count = _validated_positive_integer(epochs, "epochs")
    validated_batch_size = _validated_positive_integer(
        batch_size,
        "batch_size",
    )
    validated_learning_rate = float(learning_rate)
    if (
        not math.isfinite(validated_learning_rate)
        or validated_learning_rate <= 0.0
    ):
        raise ValueError("learning_rate must be a positive finite value")
    if not isinstance(shuffle, bool):
        raise TypeError("shuffle must be a bool")
    if on_epoch_end is not None and not callable(on_epoch_end):
        raise TypeError("on_epoch_end must be callable or None")
    validated_seed = _validated_seed(seed)

    joint_tensor, target_tensor = _as_training_tensors(
        joint_angles,
        target_distances,
    )
    training_device = torch.device(device)
    pin_memory = training_device.type == "cuda"
    generator = None
    if validated_seed is not None:
        generator = torch.Generator().manual_seed(validated_seed)

    data_loader = DataLoader(
        TensorDataset(joint_tensor, target_tensor),
        batch_size=validated_batch_size,
        shuffle=shuffle,
        generator=generator,
        pin_memory=pin_memory,
    )

    model.to(training_device)
    loss_function = nn.MSELoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=validated_learning_rate,
    )
    training_losses: list[float] = []
    optimizer_step_count = 0

    for epoch_index in range(epoch_count):
        model.train()
        epoch_squared_error = 0.0
        epoch_sample_count = 0

        for batch_joint_angles, batch_target_distances in data_loader:
            batch_joint_angles = batch_joint_angles.to(
                training_device,
                non_blocking=pin_memory,
            )
            batch_target_distances = batch_target_distances.to(
                training_device,
                non_blocking=pin_memory,
            )

            optimizer.zero_grad(set_to_none=True)
            predicted_distances = model(batch_joint_angles)
            if predicted_distances.shape != batch_target_distances.shape:
                raise ValueError(
                    "model output shape must match target_distances shape"
                )

            loss = loss_function(predicted_distances, batch_target_distances)
            if not bool(torch.isfinite(loss)):
                raise RuntimeError("training loss became non-finite")
            loss.backward()
            optimizer.step()

            current_batch_size = batch_joint_angles.shape[0]
            epoch_squared_error += loss.detach().item() * current_batch_size
            epoch_sample_count += current_batch_size
            optimizer_step_count += 1

        epoch_loss = epoch_squared_error / epoch_sample_count
        training_losses.append(epoch_loss)
        if on_epoch_end is not None:
            on_epoch_end(epoch_index + 1, epoch_loss)

    return FixedDatasetTrainingHistory(
        training_losses=training_losses,
        optimizer_step_count=optimizer_step_count,
    )


def train_cuda_resident_fixed_dataset_model(
    model: nn.Module,
    joint_angles: ArrayLike | Tensor,
    target_distances: ArrayLike | Tensor,
    *,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    device: str | torch.device = "cuda",
    shuffle: bool = True,
    seed: int | None = 0,
    on_epoch_end: EpochEndCallback | None = None,
) -> FixedDatasetTrainingHistory:
    """고정 데이터 전체를 CUDA에 상주시켜 fused·compiled 학습을 수행한다.

    입력과 정답 tensor는 학습 시작 시 한 번만 CUDA로 옮긴다. 각 epoch의
    표본 순서는 CUDA ``randperm``으로 만들고, loss 합계도 CUDA에서 누적한
    뒤 epoch 종료 시 한 번만 CPU scalar로 변환한다. optimizer는 fused
    Adam을 사용하며, forward model은 ``torch.compile``의 ``reduce-overhead``
    모드로 실행한다. 전달받은 원본 model의 parameter가 직접 갱신되므로
    호출자는 일반 model ``state_dict``를 그대로 저장할 수 있다.
    """
    epoch_count = _validated_positive_integer(epochs, "epochs")
    validated_batch_size = _validated_positive_integer(
        batch_size,
        "batch_size",
    )
    validated_learning_rate = float(learning_rate)
    if (
        not math.isfinite(validated_learning_rate)
        or validated_learning_rate <= 0.0
    ):
        raise ValueError("learning_rate must be a positive finite value")
    if not isinstance(shuffle, bool):
        raise TypeError("shuffle must be a bool")
    if on_epoch_end is not None and not callable(on_epoch_end):
        raise TypeError("on_epoch_end must be callable or None")
    validated_seed = _validated_seed(seed)

    training_device = torch.device(device)
    if training_device.type != "cuda":
        raise ValueError("CUDA-resident training requires a CUDA device")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA-resident training requires available CUDA")

    joint_tensor, target_tensor = _as_training_tensors(
        joint_angles,
        target_distances,
    )
    required_dataset_bytes = (
        joint_tensor.numel() * joint_tensor.element_size()
        + target_tensor.numel() * target_tensor.element_size()
    )
    free_cuda_bytes, _ = torch.cuda.mem_get_info(training_device)
    if required_dataset_bytes > free_cuda_bytes:
        required_mebibytes = required_dataset_bytes / (1024**2)
        free_mebibytes = free_cuda_bytes / (1024**2)
        raise RuntimeError(
            "CUDA-resident dataset does not fit in available memory: "
            f"required={required_mebibytes:.1f} MiB, "
            f"free={free_mebibytes:.1f} MiB"
        )

    joint_tensor = joint_tensor.to(training_device)
    target_tensor = target_tensor.to(training_device)
    model.to(training_device)
    compiled_model = torch.compile(model, mode="reduce-overhead")
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=validated_learning_rate,
        fused=True,
    )
    generator = None
    if validated_seed is not None:
        generator = torch.Generator(device=training_device).manual_seed(
            validated_seed
        )

    number_of_samples = joint_tensor.shape[0]
    loss_function = nn.MSELoss()
    training_losses: list[float] = []
    optimizer_step_count = 0

    for epoch_index in range(epoch_count):
        compiled_model.train()
        sample_order = None
        if shuffle:
            sample_order = torch.randperm(
                number_of_samples,
                generator=generator,
                device=training_device,
            )
        epoch_squared_error = torch.zeros((), device=training_device)

        for start_index in range(0, number_of_samples, validated_batch_size):
            end_index = start_index + validated_batch_size
            if sample_order is None:
                batch_joint_angles = joint_tensor[start_index:end_index]
                batch_target_distances = target_tensor[start_index:end_index]
            else:
                batch_indices = sample_order[start_index:end_index]
                batch_joint_angles = joint_tensor[batch_indices]
                batch_target_distances = target_tensor[batch_indices]

            optimizer.zero_grad(set_to_none=True)
            predicted_distances = compiled_model(batch_joint_angles)
            if predicted_distances.shape != batch_target_distances.shape:
                raise ValueError(
                    "model output shape must match target_distances shape"
                )

            loss = loss_function(predicted_distances, batch_target_distances)
            if not bool(torch.isfinite(loss)):
                raise RuntimeError("training loss became non-finite")
            loss.backward()
            optimizer.step()

            current_batch_size = batch_joint_angles.shape[0]
            epoch_squared_error += loss.detach() * current_batch_size
            optimizer_step_count += 1

        epoch_loss = (epoch_squared_error / number_of_samples).item()
        training_losses.append(epoch_loss)
        if on_epoch_end is not None:
            on_epoch_end(epoch_index + 1, epoch_loss)

    return FixedDatasetTrainingHistory(
        training_losses=training_losses,
        optimizer_step_count=optimizer_step_count,
    )
