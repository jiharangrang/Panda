"""변경되는 데이터에서 optimizer 상태를 유지하는 반복 학습."""

import math
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass

import torch
from numpy.typing import ArrayLike
from torch import Tensor, nn


ITERATIVE_TRAINING_STATE_VERSION = 1

GlobalEpochEndCallback = Callable[[int, float], None]


@dataclass(frozen=True)
class IterativeTrainingRoundHistory:
    """한 회차의 loss와 회차 종료 시 누적 학습 상태."""

    start_epoch: int
    end_epoch: int
    training_losses: list[float]
    optimizer_step_count: int
    total_optimizer_step_count: int


def _validated_positive_integer(value: int, name: str) -> int:
    """학습 설정의 양의 정수를 검증한다."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def _validated_nonnegative_integer(value: object, name: str) -> int:
    """checkpoint의 누적 횟수를 음이 아닌 정수로 검증한다."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be nonnegative")
    return value


def _validated_learning_rate(value: float) -> float:
    """Adam learning rate를 유한한 양수로 검증한다."""
    learning_rate = float(value)
    if not math.isfinite(learning_rate) or learning_rate <= 0.0:
        raise ValueError("learning_rate must be a positive finite value")
    return learning_rate


def _validated_seed(value: int) -> int:
    """shuffle generator의 초기 seed를 검증한다."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("seed must be an integer")
    if value < 0:
        raise ValueError("seed must be nonnegative")
    return value


def _validated_training_tensors(
    joint_angles: ArrayLike | Tensor,
    target_distances: ArrayLike | Tensor,
) -> tuple[Tensor, Tensor]:
    """한 회차 데이터의 행 대응과 유한성을 확인한다."""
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


def _validated_losses(value: object, completed_epochs: int) -> list[float]:
    """checkpoint loss가 완료 epoch와 일치하는지 확인한다."""
    if not isinstance(value, list):
        raise TypeError("training_losses must be a list")
    losses = [float(loss) for loss in value]
    if len(losses) != completed_epochs:
        raise ValueError("training_losses length must equal completed_epochs")
    if not all(math.isfinite(loss) and loss >= 0.0 for loss in losses):
        raise ValueError("training_losses must contain nonnegative finite values")
    return losses


class IterativeFixedDatasetTrainer:
    """모델·Adam·RNG를 유지하며 여러 데이터 회차를 학습한다."""

    def __init__(
        self,
        model: nn.Module,
        *,
        batch_size: int,
        learning_rate: float,
        device: str | torch.device = "cpu",
        shuffle: bool = True,
        seed: int = 0,
        cuda_fast_path: bool = False,
    ) -> None:
        if not isinstance(model, nn.Module):
            raise TypeError("model must be a torch.nn.Module")
        if not isinstance(shuffle, bool):
            raise TypeError("shuffle must be a bool")
        if not isinstance(cuda_fast_path, bool):
            raise TypeError("cuda_fast_path must be a bool")

        training_device = torch.device(device)
        if training_device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        if cuda_fast_path and training_device.type != "cuda":
            raise ValueError("CUDA fast path requires a CUDA device")

        self._model = model
        self._batch_size = _validated_positive_integer(
            batch_size,
            "batch_size",
        )
        self._learning_rate = _validated_learning_rate(learning_rate)
        self._device = training_device
        self._shuffle = shuffle
        self._seed = _validated_seed(seed)
        self._cuda_fast_path = cuda_fast_path

        self._model.to(self._device)
        self._forward_model: nn.Module = self._model
        if self._cuda_fast_path:
            self._forward_model = torch.compile(
                self._model,
                mode="reduce-overhead",
            )
        self._optimizer = torch.optim.Adam(
            self._model.parameters(),
            lr=self._learning_rate,
            fused=self._cuda_fast_path,
        )
        self._generator = torch.Generator(device=self._device).manual_seed(
            self._seed
        )
        self._completed_epochs = 0
        self._optimizer_step_count = 0
        self._training_losses: list[float] = []

    @property
    def model(self) -> nn.Module:
        """checkpoint와 최종 평가에 사용할 원본 모델을 반환한다."""
        return self._model

    @property
    def device(self) -> torch.device:
        """실제 학습 장치를 반환한다."""
        return self._device

    @property
    def completed_epochs(self) -> int:
        """모든 회차에서 완료한 누적 epoch 수를 반환한다."""
        return self._completed_epochs

    @property
    def optimizer_step_count(self) -> int:
        """모든 회차의 누적 Adam update 수를 반환한다."""
        return self._optimizer_step_count

    @property
    def training_losses(self) -> tuple[float, ...]:
        """외부에서 수정할 수 없는 누적 epoch loss를 반환한다."""
        return tuple(self._training_losses)

    def _checkpoint_settings(self) -> dict[str, object]:
        """resume 시 반드시 같아야 하는 학습 설정을 반환한다."""
        return {
            "batch_size": self._batch_size,
            "learning_rate": self._learning_rate,
            "device": str(self._device),
            "shuffle": self._shuffle,
            "seed": self._seed,
            "cuda_fast_path": self._cuda_fast_path,
        }

    def _check_cuda_dataset_memory(
        self,
        joint_tensor: Tensor,
        target_tensor: Tensor,
    ) -> None:
        """CUDA 상주 데이터가 남은 VRAM에 들어가는지 확인한다."""
        if not self._cuda_fast_path:
            return
        required_bytes = (
            joint_tensor.numel() * joint_tensor.element_size()
            + target_tensor.numel() * target_tensor.element_size()
        )
        free_bytes, _ = torch.cuda.mem_get_info(self._device)
        if required_bytes > free_bytes:
            required_mebibytes = required_bytes / (1024**2)
            free_mebibytes = free_bytes / (1024**2)
            raise RuntimeError(
                "CUDA-resident dataset does not fit in available memory: "
                f"required={required_mebibytes:.1f} MiB, "
                f"free={free_mebibytes:.1f} MiB"
            )

    def train_round(
        self,
        joint_angles: ArrayLike | Tensor,
        target_distances: ArrayLike | Tensor,
        *,
        epochs: int,
        on_epoch_end: GlobalEpochEndCallback | None = None,
    ) -> IterativeTrainingRoundHistory:
        """현재 데이터를 학습하고 상태를 다음 회차로 유지한다."""
        epoch_count = _validated_positive_integer(epochs, "epochs")
        if on_epoch_end is not None and not callable(on_epoch_end):
            raise TypeError("on_epoch_end must be callable or None")
        joint_tensor, target_tensor = _validated_training_tensors(
            joint_angles,
            target_distances,
        )
        self._check_cuda_dataset_memory(joint_tensor, target_tensor)
        joint_tensor = joint_tensor.to(self._device)
        target_tensor = target_tensor.to(self._device)

        number_of_samples = joint_tensor.shape[0]
        loss_function = nn.MSELoss()
        round_losses: list[float] = []
        round_optimizer_steps = 0
        start_epoch = self._completed_epochs + 1

        for _ in range(epoch_count):
            self._forward_model.train()
            sample_order = None
            if self._shuffle:
                sample_order = torch.randperm(
                    number_of_samples,
                    generator=self._generator,
                    device=self._device,
                )
            epoch_squared_error = torch.zeros((), device=self._device)
            epoch_optimizer_steps = 0

            for start_index in range(
                0,
                number_of_samples,
                self._batch_size,
            ):
                end_index = start_index + self._batch_size
                if sample_order is None:
                    batch_joint_angles = joint_tensor[start_index:end_index]
                    batch_target_distances = target_tensor[
                        start_index:end_index
                    ]
                else:
                    batch_indices = sample_order[start_index:end_index]
                    batch_joint_angles = joint_tensor[batch_indices]
                    batch_target_distances = target_tensor[batch_indices]

                self._optimizer.zero_grad(set_to_none=True)
                predictions = self._forward_model(batch_joint_angles)
                if predictions.shape != batch_target_distances.shape:
                    raise ValueError(
                        "model output shape must match target_distances shape"
                    )
                loss = loss_function(predictions, batch_target_distances)
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError("training loss became non-finite")
                loss.backward()
                self._optimizer.step()

                current_batch_size = batch_joint_angles.shape[0]
                epoch_squared_error += loss.detach() * current_batch_size
                round_optimizer_steps += 1
                epoch_optimizer_steps += 1

            epoch_loss = (epoch_squared_error / number_of_samples).item()
            self._completed_epochs += 1
            self._optimizer_step_count += epoch_optimizer_steps
            round_losses.append(epoch_loss)
            self._training_losses.append(epoch_loss)
            if on_epoch_end is not None:
                on_epoch_end(self._completed_epochs, epoch_loss)

        return IterativeTrainingRoundHistory(
            start_epoch=start_epoch,
            end_epoch=self._completed_epochs,
            training_losses=round_losses,
            optimizer_step_count=round_optimizer_steps,
            total_optimizer_step_count=self._optimizer_step_count,
        )

    def state_dict(self) -> dict[str, object]:
        """정확한 재개에 필요한 독립 snapshot을 반환한다."""
        return {
            "version": ITERATIVE_TRAINING_STATE_VERSION,
            "settings": deepcopy(self._checkpoint_settings()),
            "model_state_dict": deepcopy(self._model.state_dict()),
            "optimizer_state_dict": deepcopy(self._optimizer.state_dict()),
            "generator_state": self._generator.get_state().clone(),
            "completed_epochs": self._completed_epochs,
            "optimizer_step_count": self._optimizer_step_count,
            "training_losses": list(self._training_losses),
        }

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        """동일 설정의 snapshot에서 전체 학습 상태를 복원한다."""
        if not isinstance(state, Mapping):
            raise TypeError("state must be a mapping")
        required_keys = {
            "version",
            "settings",
            "model_state_dict",
            "optimizer_state_dict",
            "generator_state",
            "completed_epochs",
            "optimizer_step_count",
            "training_losses",
        }
        missing_keys = required_keys.difference(state)
        if missing_keys:
            missing_names = ", ".join(sorted(missing_keys))
            raise ValueError(f"state is missing required keys: {missing_names}")
        if state["version"] != ITERATIVE_TRAINING_STATE_VERSION:
            raise ValueError("unsupported iterative training state version")
        if state["settings"] != self._checkpoint_settings():
            raise ValueError("checkpoint settings do not match trainer settings")

        completed_epochs = _validated_nonnegative_integer(
            state["completed_epochs"],
            "completed_epochs",
        )
        optimizer_step_count = _validated_nonnegative_integer(
            state["optimizer_step_count"],
            "optimizer_step_count",
        )
        training_losses = _validated_losses(
            state["training_losses"],
            completed_epochs,
        )
        generator_state = state["generator_state"]
        if not isinstance(generator_state, Tensor):
            raise TypeError("generator_state must be a torch Tensor")
        model_state = state["model_state_dict"]
        optimizer_state = state["optimizer_state_dict"]
        if not isinstance(model_state, Mapping):
            raise TypeError("model_state_dict must be a mapping")
        if not isinstance(optimizer_state, Mapping):
            raise TypeError("optimizer_state_dict must be a mapping")

        self._model.load_state_dict(model_state, strict=True)
        self._optimizer.load_state_dict(optimizer_state)
        self._generator.set_state(generator_state)
        self._completed_epochs = completed_epochs
        self._optimizer_step_count = optimizer_step_count
        self._training_losses = training_losses
