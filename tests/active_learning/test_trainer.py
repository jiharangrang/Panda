"""Active learning 데이터 교체와 한 단계 재학습 테스트."""

import numpy as np
import pytest
import torch

from snu_alcd.active_learning.trainer import (
    replace_training_samples,
    run_active_learning_step,
)
from snu_alcd.models.joint_nn import JointNN


def _paired_example_data(
    number_of_samples: int,
) -> tuple[np.ndarray, np.ndarray]:
    """첫 관절각과 거리 값이 같아서 짝을 확인하기 쉬운 데이터를 만든다."""
    first_column = np.arange(number_of_samples, dtype=float)
    joint_angles = np.column_stack((first_column, first_column + 100.0))
    distances = first_column.reshape(-1, 1)
    return joint_angles, distances


def test_replacement_preserves_size_and_joint_distance_pairs() -> None:
    """기존 행과 새 행의 관절각-거리 짝을 유지하며 개수만큼 교체한다."""
    joint_angles, distances = _paired_example_data(5)
    new_joint_angles = np.array([[-1.0, 10.0], [-2.0, 20.0]])
    new_distances = np.array([[-1.0], [-2.0]])

    updated_angles, updated_distances, removed_indices = (
        replace_training_samples(
            joint_angles,
            distances,
            new_joint_angles,
            new_distances,
            seed=3,
        )
    )

    assert updated_angles.shape == (5, 2)
    assert updated_distances.shape == (5, 1)
    assert removed_indices.shape == (2,)
    np.testing.assert_array_equal(
        updated_angles[:, :1],
        updated_distances,
    )
    np.testing.assert_array_equal(updated_angles[-2:], new_joint_angles)
    np.testing.assert_array_equal(updated_distances[-2:], new_distances)


def test_replacement_is_reproducible_and_has_no_duplicate_indices() -> None:
    """같은 seed는 중복 없는 같은 제거 index를 선택한다."""
    joint_angles, distances = _paired_example_data(10)
    new_joint_angles = np.array([[-1.0, 0.0], [-2.0, 0.0], [-3.0, 0.0]])
    new_distances = new_joint_angles[:, :1]

    first_result = replace_training_samples(
        joint_angles,
        distances,
        new_joint_angles,
        new_distances,
        seed=9,
    )
    second_result = replace_training_samples(
        joint_angles,
        distances,
        new_joint_angles,
        new_distances,
        seed=9,
    )

    np.testing.assert_array_equal(first_result[2], second_result[2])
    assert np.unique(first_result[2]).size == 3


def test_active_learning_step_labels_replaces_and_retrains() -> None:
    """한 단계에서 기본 50개를 정확히 labeling하고 크기를 유지한다."""
    random_generator = np.random.default_rng(21)
    joint_angles = random_generator.uniform(
        0.0,
        2.0 * np.pi,
        size=(60, 2),
    )
    distances = (joint_angles[:, :1] - np.pi) / np.pi
    validation_angles = random_generator.uniform(
        0.0,
        2.0 * np.pi,
        size=(20, 2),
    )
    validation_distances = (validation_angles[:, :1] - np.pi) / np.pi
    torch.manual_seed(4)
    model = JointNN(input_dimension=2, hidden_dimensions=(8,))

    result = run_active_learning_step(
        model=model,
        joint_angles=joint_angles,
        distances=distances,
        validation_joint_angles=validation_angles,
        validation_distances=validation_distances,
        ground_truth_distance_function=(
            lambda angles: (angles[:, :1] - np.pi) / np.pi
        ),
        joint_limits=((0.0, 2.0 * np.pi), (0.0, 2.0 * np.pi)),
        periodic_joints=(True, True),
        maximum_steps=10,
        epochs=3,
        batch_size=60,
        sampling_seed=5,
        replacement_seed=6,
        training_seed=7,
    )

    assert result.updated_joint_angles.shape == (60, 2)
    assert result.updated_distances.shape == (60, 1)
    assert result.new_joint_angles.shape == (50, 2)
    assert result.new_distances.shape == (50, 1)
    assert result.removed_indices.shape == (50,)
    np.testing.assert_allclose(
        result.new_distances,
        (result.new_joint_angles[:, :1] - np.pi) / np.pi,
    )
    assert len(result.training_history.training_losses) == 3
    assert len(result.training_history.validation_losses) == 3
    assert result.training_history.best_epoch is not None


def test_invalid_ground_truth_distance_shape_is_rejected() -> None:
    """정확한 거리 함수가 열 벡터를 반환하지 않으면 학습하지 않는다."""
    joint_angles = np.zeros((5, 2))
    distances = np.zeros((5, 1))
    model = JointNN(input_dimension=2, hidden_dimensions=(4,))

    with pytest.raises(ValueError, match="must return shape"):
        run_active_learning_step(
            model=model,
            joint_angles=joint_angles,
            distances=distances,
            validation_joint_angles=joint_angles,
            validation_distances=distances,
            ground_truth_distance_function=lambda angles: np.zeros(
                angles.shape[0]
            ),
            joint_limits=((0.0, 1.0), (0.0, 1.0)),
            number_of_new_samples=2,
            maximum_steps=1,
        )


def test_more_new_samples_than_training_rows_are_rejected() -> None:
    """현재 데이터보다 많은 행을 한 번에 교체할 수 없다."""
    joint_angles, distances = _paired_example_data(2)
    new_joint_angles, new_distances = _paired_example_data(3)

    with pytest.raises(ValueError, match="cannot contain more rows"):
        replace_training_samples(
            joint_angles,
            distances,
            new_joint_angles,
            new_distances,
        )
