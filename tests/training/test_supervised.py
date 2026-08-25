"""Supervised MSE 학습 과정 테스트."""

import numpy as np
import pytest
import torch

from snu_alcd.models.joint_nn import JointNN
from snu_alcd.training.supervised import train_model


def _linear_example_dataset() -> tuple[np.ndarray, np.ndarray]:
    """학습 동작을 빠르게 확인할 수 있는 간단한 거리 함수를 만든다."""
    random_generator = np.random.default_rng(5)
    joint_angles = random_generator.uniform(-1.0, 1.0, size=(64, 2))
    target_distances = (
        0.5 * joint_angles[:, 0] - 0.25 * joint_angles[:, 1] + 0.1
    ).reshape(-1, 1)

    return joint_angles, target_distances


def test_training_reduces_loss_and_records_each_epoch() -> None:
    """간단한 거리 데이터에서는 학습하며 MSE가 감소한다."""
    joint_angles, target_distances = _linear_example_dataset()
    torch.manual_seed(3)
    model = JointNN(input_dimension=2, hidden_dimensions=(16, 16))

    history = train_model(
        model,
        joint_angles,
        target_distances,
        epochs=80,
        batch_size=16,
        learning_rate=1e-2,
        seed=11,
    )

    assert len(history.training_losses) == 80
    assert np.all(np.isfinite(history.training_losses))
    assert history.training_losses[-1] < history.training_losses[0]
    assert history.validation_losses == []
    assert history.best_epoch is None


def test_training_updates_model_parameters() -> None:
    """한 epoch을 학습해도 적어도 하나의 파라미터가 변경된다."""
    joint_angles, target_distances = _linear_example_dataset()
    torch.manual_seed(7)
    model = JointNN(input_dimension=2, hidden_dimensions=(8,))
    parameters_before_training = [
        parameter.detach().clone() for parameter in model.parameters()
    ]

    train_model(
        model,
        joint_angles,
        target_distances,
        epochs=1,
        batch_size=64,
        learning_rate=1e-2,
    )

    assert any(
        not torch.equal(before, after)
        for before, after in zip(parameters_before_training, model.parameters())
    )


def test_mismatched_input_and_target_rows_are_rejected() -> None:
    """입력과 정답의 데이터 개수가 다르면 학습을 시작하지 않는다."""
    model = JointNN(input_dimension=2, hidden_dimensions=(8,))
    joint_angles = np.zeros((4, 2))
    target_distances = np.zeros((3, 1))

    with pytest.raises(ValueError, match="must have the same rows"):
        train_model(model, joint_angles, target_distances)


def test_validation_history_and_best_model_are_restored() -> None:
    """Validation loss가 가장 낮았던 epoch의 모델이 학습 후 복원된다."""
    training_angles, training_distances = _linear_example_dataset()
    validation_angles = training_angles[::2]
    validation_distances = training_distances[::2]
    torch.manual_seed(13)
    model = JointNN(input_dimension=2, hidden_dimensions=(16, 16))

    history = train_model(
        model,
        training_angles,
        training_distances,
        validation_joint_angles=validation_angles,
        validation_target_distances=validation_distances,
        epochs=60,
        batch_size=16,
        learning_rate=1e-2,
        seed=17,
    )

    assert len(history.validation_losses) == 60
    assert history.best_epoch == int(np.argmin(history.validation_losses)) + 1
    assert history.best_validation_loss == min(history.validation_losses)

    model.eval()
    with torch.no_grad():
        restored_predictions = model(
            torch.as_tensor(validation_angles, dtype=torch.float32)
        )
    restored_mse = torch.mean(
        (
            restored_predictions
            - torch.as_tensor(validation_distances, dtype=torch.float32)
        )
        ** 2
    ).item()
    np.testing.assert_allclose(
        restored_mse,
        history.best_validation_loss,
        rtol=1e-6,
    )
