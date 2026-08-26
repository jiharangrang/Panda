"""대용량 고정 데이터셋 supervised 학습 테스트."""

import math
from copy import deepcopy

import numpy as np
import pytest
import torch

from snu_alcd.models.joint_nn import JointNN
from snu_alcd.training.fixed_dataset import (
    train_cuda_resident_fixed_dataset_model,
    train_fixed_dataset_model,
)


def _seven_dof_linear_dataset(
    sample_count: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Panda 입력 형태를 가진 학습 가능한 선형 거리 예제를 만든다."""
    random_generator = np.random.default_rng(17)
    joint_angles = random_generator.uniform(
        -1.0,
        1.0,
        size=(sample_count, 7),
    )
    coefficients = np.array(
        [0.45, -0.30, 0.20, -0.15, 0.10, 0.05, -0.25]
    )
    target_distances = (
        joint_angles @ coefficients + 0.03
    ).reshape(-1, 1)

    return joint_angles, target_distances


def test_seven_dof_fixed_training_reduces_loss() -> None:
    """7차원 관절각 거리 예제에서 epoch loss가 감소한다."""
    joint_angles, target_distances = _seven_dof_linear_dataset()
    torch.manual_seed(5)
    model = JointNN(input_dimension=7, hidden_dimensions=(32, 32))

    history = train_fixed_dataset_model(
        model,
        joint_angles,
        target_distances,
        epochs=50,
        batch_size=64,
        learning_rate=1e-2,
        seed=11,
    )

    assert len(history.training_losses) == 50
    assert np.all(np.isfinite(history.training_losses))
    assert history.training_losses[-1] < history.training_losses[0]


def test_fixed_epoch_count_controls_optimizer_step_count() -> None:
    """마지막 epoch까지 모든 mini-batch를 정확히 한 번씩 학습한다."""
    joint_angles, target_distances = _seven_dof_linear_dataset(10)
    model = JointNN(input_dimension=7, hidden_dimensions=(8,))

    history = train_fixed_dataset_model(
        model,
        joint_angles,
        target_distances,
        epochs=3,
        batch_size=4,
        learning_rate=1e-3,
        shuffle=False,
    )

    assert len(history.training_losses) == 3
    assert history.optimizer_step_count == 9


def test_epoch_callback_receives_one_based_epoch_and_loss() -> None:
    """tmux 로그용 callback은 매 epoch의 번호와 기록 loss를 전달한다."""
    joint_angles, target_distances = _seven_dof_linear_dataset(12)
    model = JointNN(input_dimension=7, hidden_dimensions=(8,))
    callback_values: list[tuple[int, float]] = []

    history = train_fixed_dataset_model(
        model,
        joint_angles,
        target_distances,
        epochs=3,
        batch_size=4,
        learning_rate=1e-3,
        on_epoch_end=lambda epoch, loss: callback_values.append((epoch, loss)),
    )

    assert [epoch for epoch, _ in callback_values] == [1, 2, 3]
    np.testing.assert_allclose(
        [loss for _, loss in callback_values],
        history.training_losses,
    )


def test_fixed_training_keeps_last_epoch_parameters() -> None:
    """validation 복원 없이 마지막 optimizer 업데이트를 모델에 유지한다."""
    joint_angles, target_distances = _seven_dof_linear_dataset(32)
    torch.manual_seed(7)
    model = JointNN(input_dimension=7, hidden_dimensions=(8,))
    parameters_before_training = deepcopy(model.state_dict())

    train_fixed_dataset_model(
        model,
        joint_angles,
        target_distances,
        epochs=1,
        batch_size=32,
        learning_rate=1e-2,
    )

    assert any(
        not torch.equal(parameters_before_training[name], parameter)
        for name, parameter in model.state_dict().items()
    )


@pytest.mark.parametrize(
    ("joint_angles", "target_distances", "error_message"),
    [
        (np.zeros(7), np.zeros((1, 1)), "joint_angles must have shape"),
        (np.zeros((2, 7)), np.zeros(2), "target_distances must have shape"),
        (
            np.zeros((2, 7)),
            np.zeros((3, 1)),
            "must have the same rows",
        ),
        (
            np.full((2, 7), np.nan),
            np.zeros((2, 1)),
            "joint_angles must contain only finite values",
        ),
        (
            np.zeros((2, 7)),
            np.full((2, 1), np.inf),
            "target_distances must contain only finite values",
        ),
    ],
)
def test_invalid_training_arrays_are_rejected(
    joint_angles: np.ndarray,
    target_distances: np.ndarray,
    error_message: str,
) -> None:
    """형태가 다르거나 유한하지 않은 학습 배열은 거부한다."""
    model = JointNN(input_dimension=7, hidden_dimensions=(8,))

    with pytest.raises(ValueError, match=error_message):
        train_fixed_dataset_model(
            model,
            joint_angles,
            target_distances,
            epochs=1,
            batch_size=2,
            learning_rate=1e-3,
        )


@pytest.mark.parametrize(
    ("keyword_arguments", "error_type", "error_message"),
    [
        ({"epochs": 0}, ValueError, "epochs must be positive"),
        ({"batch_size": 0}, ValueError, "batch_size must be positive"),
        (
            {"learning_rate": math.inf},
            ValueError,
            "learning_rate must be a positive finite value",
        ),
        ({"shuffle": 1}, TypeError, "shuffle must be a bool"),
        ({"seed": -1}, ValueError, "seed must be nonnegative"),
        (
            {"on_epoch_end": 1},
            TypeError,
            "on_epoch_end must be callable or None",
        ),
    ],
)
def test_invalid_training_settings_are_rejected(
    keyword_arguments: dict[str, object],
    error_type: type[Exception],
    error_message: str,
) -> None:
    """잘못된 epoch, batch, 학습률, shuffle 및 seed를 거부한다."""
    joint_angles, target_distances = _seven_dof_linear_dataset(8)
    settings: dict[str, object] = {
        "epochs": 1,
        "batch_size": 4,
        "learning_rate": 1e-3,
    }
    settings.update(keyword_arguments)
    model = JointNN(input_dimension=7, hidden_dimensions=(8,))

    with pytest.raises(error_type, match=error_message):
        train_fixed_dataset_model(
            model,
            joint_angles,
            target_distances,
            **settings,
        )


def test_model_input_dimension_must_match_training_data() -> None:
    """7차원 데이터에 다른 입력 차원의 모델을 사용하면 거부한다."""
    joint_angles, target_distances = _seven_dof_linear_dataset(8)
    model = JointNN(input_dimension=6, hidden_dimensions=(8,))

    with pytest.raises(ValueError, match="must match input_dimension"):
        train_fixed_dataset_model(
            model,
            joint_angles,
            target_distances,
            epochs=1,
            batch_size=8,
            learning_rate=1e-3,
        )


def test_cuda_resident_training_rejects_non_cuda_device() -> None:
    """CUDA fast path를 CPU로 요청하면 데이터 이동 전에 명확히 거부한다."""
    joint_angles, target_distances = _seven_dof_linear_dataset(8)
    model = JointNN(input_dimension=7, hidden_dimensions=(8,))

    with pytest.raises(ValueError, match="requires a CUDA device"):
        train_cuda_resident_fixed_dataset_model(
            model,
            joint_angles,
            target_distances,
            epochs=1,
            batch_size=8,
            learning_rate=1e-3,
            device="cpu",
        )
