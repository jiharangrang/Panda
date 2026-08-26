"""상태 유지형 반복 고정 데이터 학습 테스트."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import Tensor, nn

from snu_alcd.models.joint_nn import JointNN
from snu_alcd.training.iterative_fixed_dataset import (
    ITERATIVE_TRAINING_STATE_VERSION,
    IterativeFixedDatasetTrainer,
)


def _linear_dataset(
    sample_count: int = 32,
    *,
    offset: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """작은 7차원 선형 데이터를 만든다."""
    random_generator = np.random.default_rng(37)
    joint_angles = random_generator.uniform(
        -1.0,
        1.0,
        size=(sample_count, 7),
    )
    coefficients = np.array(
        [0.30, -0.20, 0.15, -0.10, 0.05, 0.25, -0.35]
    )
    distances = (joint_angles @ coefficients + offset).reshape(-1, 1)
    return joint_angles, distances


def _model_from_state(initial_state: dict[str, Tensor]) -> JointNN:
    """같은 초기 가중치의 작은 JointNN을 만든다."""
    model = JointNN(input_dimension=7, hidden_dimensions=(16, 16))
    model.load_state_dict(initial_state)
    return model


def _make_trainer(
    initial_state: dict[str, Tensor],
    *,
    batch_size: int = 8,
    seed: int = 41,
) -> IterativeFixedDatasetTrainer:
    """동일한 CPU 반복 학습 세션을 생성한다."""
    return IterativeFixedDatasetTrainer(
        _model_from_state(initial_state),
        batch_size=batch_size,
        learning_rate=1e-3,
        device="cpu",
        shuffle=True,
        seed=seed,
    )


@pytest.fixture()
def initial_model_state() -> dict[str, Tensor]:
    """테스트마다 동일하게 복사할 초기 모델 state를 반환한다."""
    torch.manual_seed(31)
    model = JointNN(input_dimension=7, hidden_dimensions=(16, 16))
    return deepcopy(model.state_dict())


def test_multiple_rounds_keep_global_epoch_losses_and_optimizer_steps(
    initial_model_state: dict[str, Tensor],
) -> None:
    """두 데이터 회차에서 누적 epoch와 Adam step을 유지한다."""
    first_angles, first_distances = _linear_dataset(offset=0.0)
    second_angles, second_distances = _linear_dataset(offset=0.2)
    trainer = _make_trainer(initial_model_state)

    first_history = trainer.train_round(
        first_angles,
        first_distances,
        epochs=2,
    )
    second_history = trainer.train_round(
        second_angles,
        second_distances,
        epochs=3,
    )

    assert first_history.start_epoch == 1
    assert first_history.end_epoch == 2
    assert first_history.optimizer_step_count == 8
    assert second_history.start_epoch == 3
    assert second_history.end_epoch == 5
    assert second_history.optimizer_step_count == 12
    assert second_history.total_optimizer_step_count == 20
    assert trainer.completed_epochs == 5
    assert trainer.optimizer_step_count == 20
    assert len(trainer.training_losses) == 5
    assert np.all(np.isfinite(trainer.training_losses))


def test_resume_matches_uninterrupted_model_optimizer_rng_and_losses(
    initial_model_state: dict[str, Tensor],
    tmp_path: Path,
) -> None:
    """복원 학습이 끊지 않은 학습과 정확히 같아진다."""
    joint_angles, target_distances = _linear_dataset()
    uninterrupted = _make_trainer(initial_model_state)
    interrupted = _make_trainer(initial_model_state)

    uninterrupted.train_round(
        joint_angles,
        target_distances,
        epochs=4,
    )
    interrupted.train_round(
        joint_angles,
        target_distances,
        epochs=2,
    )
    checkpoint_path = tmp_path / "iterative_state.pt"
    torch.save(interrupted.state_dict(), checkpoint_path)
    checkpoint = torch.load(checkpoint_path, weights_only=True)
    resumed = _make_trainer(initial_model_state)
    resumed.load_state_dict(checkpoint)
    resumed.train_round(
        joint_angles,
        target_distances,
        epochs=2,
    )

    assert resumed.completed_epochs == uninterrupted.completed_epochs == 4
    assert resumed.optimizer_step_count == uninterrupted.optimizer_step_count
    np.testing.assert_array_equal(
        resumed.training_losses,
        uninterrupted.training_losses,
    )
    for name, expected_parameter in uninterrupted.model.state_dict().items():
        torch.testing.assert_close(
            resumed.model.state_dict()[name],
            expected_parameter,
            rtol=0.0,
            atol=0.0,
        )
    resumed_state = resumed.state_dict()
    uninterrupted_state = uninterrupted.state_dict()
    torch.testing.assert_close(
        resumed_state["generator_state"],
        uninterrupted_state["generator_state"],
        rtol=0.0,
        atol=0.0,
    )
    resumed_optimizer = resumed_state["optimizer_state_dict"]
    uninterrupted_optimizer = uninterrupted_state["optimizer_state_dict"]
    assert resumed_optimizer.keys() == uninterrupted_optimizer.keys()
    assert resumed_optimizer["param_groups"] == uninterrupted_optimizer[
        "param_groups"
    ]
    for parameter_id, expected_values in uninterrupted_optimizer[
        "state"
    ].items():
        actual_values = resumed_optimizer["state"][parameter_id]
        for key, expected_value in expected_values.items():
            torch.testing.assert_close(
                actual_values[key],
                expected_value,
                rtol=0.0,
                atol=0.0,
            )


def test_checkpoint_snapshot_is_independent_of_later_training(
    initial_model_state: dict[str, Tensor],
) -> None:
    """반환한 snapshot tensor가 이후 모델 update로 바뀌지 않는다."""
    joint_angles, target_distances = _linear_dataset()
    trainer = _make_trainer(initial_model_state)
    trainer.train_round(joint_angles, target_distances, epochs=1)
    snapshot = trainer.state_dict()
    snapshot_model = deepcopy(snapshot["model_state_dict"])

    trainer.train_round(joint_angles, target_distances, epochs=1)

    for name, expected_parameter in snapshot_model.items():
        torch.testing.assert_close(
            snapshot["model_state_dict"][name],
            expected_parameter,
            rtol=0.0,
            atol=0.0,
        )


def test_epoch_callback_receives_global_epoch_across_rounds(
    initial_model_state: dict[str, Tensor],
) -> None:
    """callback epoch 번호가 새 회차에도 이어진다."""
    joint_angles, target_distances = _linear_dataset()
    trainer = _make_trainer(initial_model_state)
    callback_values: list[tuple[int, float]] = []

    for _ in range(2):
        trainer.train_round(
            joint_angles,
            target_distances,
            epochs=2,
            on_epoch_end=lambda epoch, loss: callback_values.append(
                (epoch, loss)
            ),
        )

    assert [epoch for epoch, _ in callback_values] == [1, 2, 3, 4]
    np.testing.assert_array_equal(
        [loss for _, loss in callback_values],
        trainer.training_losses,
    )


def test_state_dict_records_version_settings_and_counters(
    initial_model_state: dict[str, Tensor],
) -> None:
    """resume snapshot이 재현에 필요한 설정과 누적값을 기록한다."""
    joint_angles, target_distances = _linear_dataset(sample_count=10)
    trainer = _make_trainer(initial_model_state, batch_size=4, seed=47)
    trainer.train_round(joint_angles, target_distances, epochs=2)

    state = trainer.state_dict()

    assert state["version"] == ITERATIVE_TRAINING_STATE_VERSION
    assert state["settings"] == {
        "batch_size": 4,
        "learning_rate": 1e-3,
        "device": "cpu",
        "shuffle": True,
        "seed": 47,
        "cuda_fast_path": False,
    }
    assert state["completed_epochs"] == 2
    assert state["optimizer_step_count"] == 6
    assert len(state["training_losses"]) == 2


def test_mismatched_checkpoint_settings_are_rejected(
    initial_model_state: dict[str, Tensor],
) -> None:
    """batch size가 다른 세션의 checkpoint를 거부한다."""
    original = _make_trainer(initial_model_state, batch_size=8)
    mismatched = _make_trainer(initial_model_state, batch_size=16)

    with pytest.raises(ValueError, match="settings do not match"):
        mismatched.load_state_dict(original.state_dict())


def test_corrupted_checkpoint_loss_length_is_rejected(
    initial_model_state: dict[str, Tensor],
) -> None:
    """완료 epoch와 loss 개수가 다른 손상된 checkpoint를 거부한다."""
    trainer = _make_trainer(initial_model_state)
    state = trainer.state_dict()
    state["completed_epochs"] = 1

    with pytest.raises(ValueError, match="length must equal"):
        trainer.load_state_dict(state)


class WrongOutputShapeModel(nn.Module):
    """거리 열 벡터 대신 두 열을 반환하는 잘못된 모델."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(7, 2)

    def forward(self, joint_angles: Tensor) -> Tensor:
        return self.linear(joint_angles)


def test_wrong_model_output_shape_is_rejected() -> None:
    """잘못된 모델 출력은 optimizer step 전에 거부한다."""
    joint_angles, target_distances = _linear_dataset()
    trainer = IterativeFixedDatasetTrainer(
        WrongOutputShapeModel(),
        batch_size=8,
        learning_rate=1e-3,
    )

    with pytest.raises(ValueError, match="output shape must match"):
        trainer.train_round(joint_angles, target_distances, epochs=1)

    assert trainer.completed_epochs == 0
    assert trainer.optimizer_step_count == 0


@pytest.mark.parametrize(
    ("keyword_arguments", "error_type", "message"),
    [
        ({"batch_size": 0}, ValueError, "batch_size must be positive"),
        (
            {"learning_rate": float("nan")},
            ValueError,
            "learning_rate must be a positive finite value",
        ),
        ({"seed": -1}, ValueError, "seed must be nonnegative"),
        ({"shuffle": 1}, TypeError, "shuffle must be a bool"),
        (
            {"cuda_fast_path": True},
            ValueError,
            "CUDA fast path requires a CUDA device",
        ),
    ],
)
def test_invalid_trainer_settings_are_rejected(
    keyword_arguments: dict[str, object],
    error_type: type[Exception],
    message: str,
) -> None:
    """세션 생성 전에 잘못된 반복 학습 설정을 거부한다."""
    settings: dict[str, object] = {
        "batch_size": 8,
        "learning_rate": 1e-3,
        "device": "cpu",
    }
    settings.update(keyword_arguments)

    with pytest.raises(error_type, match=message):
        IterativeFixedDatasetTrainer(JointNN(input_dimension=7), **settings)


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA fast path requires a Linux NVIDIA environment",
)
def test_cuda_fast_path_trains_and_preserves_state() -> None:
    """CUDA에서 compiled model과 fused Adam 상태를 이어간다."""
    joint_angles, target_distances = _linear_dataset()
    model = JointNN(input_dimension=7, hidden_dimensions=(16, 16))
    trainer = IterativeFixedDatasetTrainer(
        model,
        batch_size=8,
        learning_rate=1e-3,
        device="cuda",
        seed=53,
        cuda_fast_path=True,
    )

    trainer.train_round(joint_angles, target_distances, epochs=1)
    checkpoint = trainer.state_dict()
    resumed = IterativeFixedDatasetTrainer(
        JointNN(input_dimension=7, hidden_dimensions=(16, 16)),
        batch_size=8,
        learning_rate=1e-3,
        device="cuda",
        seed=53,
        cuda_fast_path=True,
    )
    resumed.load_state_dict(checkpoint)
    resumed.train_round(joint_angles, target_distances, epochs=1)

    assert resumed.completed_epochs == 2
    assert resumed.optimizer_step_count == 8
    assert np.all(np.isfinite(resumed.training_losses))
