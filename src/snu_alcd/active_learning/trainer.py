"""경계 표본으로 데이터를 교체하고 JointNN을 한 단계 재학습한다."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import ArrayLike, NDArray
from torch import nn

from snu_alcd.active_learning.boundary_sampling import (
    DEFAULT_BOUNDARY_SAMPLE_COUNT,
    DEFAULT_BOUNDARY_SCALE,
    DEFAULT_MAXIMUM_STEPS,
    DEFAULT_MINIMUM_UNIFORM_VALUE,
    DEFAULT_PROPOSAL_SCALE,
    sample_boundary_configurations,
)
from snu_alcd.training.supervised import TrainingHistory, train_model


GroundTruthDistanceFunction = Callable[
    [NDArray[np.float64]],
    ArrayLike,
]


@dataclass(frozen=True)
class ActiveLearningStepResult:
    """한 active learning 단계에서 생성되고 갱신된 값을 저장한다."""

    updated_joint_angles: NDArray[np.float64]
    updated_distances: NDArray[np.float64]
    new_joint_angles: NDArray[np.float64]
    new_distances: NDArray[np.float64]
    removed_indices: NDArray[np.int64]
    training_history: TrainingHistory


def _validated_data_pair(
    joint_angles: ArrayLike,
    distances: ArrayLike,
    *,
    name: str,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """관절각과 거리 데이터가 행별로 짝을 이루는지 검사한다."""
    joint_angle_array = np.asarray(joint_angles, dtype=float)
    distance_array = np.asarray(distances, dtype=float)

    if joint_angle_array.ndim != 2 or joint_angle_array.shape[0] == 0:
        raise ValueError(
            f"{name}_joint_angles must have shape "
            "(number_of_samples, number_of_joints)"
        )
    if distance_array.ndim != 2 or distance_array.shape[1] != 1:
        raise ValueError(
            f"{name}_distances must have shape (number_of_samples, 1)"
        )
    if joint_angle_array.shape[0] != distance_array.shape[0]:
        raise ValueError(
            f"{name}_joint_angles and {name}_distances must have the same rows"
        )
    if not np.all(np.isfinite(joint_angle_array)):
        raise ValueError(f"{name}_joint_angles must contain only finite values")
    if not np.all(np.isfinite(distance_array)):
        raise ValueError(f"{name}_distances must contain only finite values")

    return joint_angle_array, distance_array


def replace_training_samples(
    joint_angles: ArrayLike,
    distances: ArrayLike,
    new_joint_angles: ArrayLike,
    new_distances: ArrayLike,
    *,
    seed: int | None = 0,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.int64],
]:
    """기존 데이터 일부를 같은 개수의 새 데이터로 무작위 교체한다."""
    current_joint_angles, current_distances = _validated_data_pair(
        joint_angles,
        distances,
        name="current",
    )
    validated_new_joint_angles, validated_new_distances = _validated_data_pair(
        new_joint_angles,
        new_distances,
        name="new",
    )

    if validated_new_joint_angles.shape[1] != current_joint_angles.shape[1]:
        raise ValueError(
            "current and new joint angles must have the same columns"
        )
    replacement_count = validated_new_joint_angles.shape[0]
    if replacement_count > current_joint_angles.shape[0]:
        raise ValueError(
            "new data cannot contain more rows than the current training data"
        )

    random_generator = np.random.default_rng(seed)
    removed_indices = np.sort(
        random_generator.choice(
            current_joint_angles.shape[0],
            size=replacement_count,
            replace=False,
        )
    )
    retained_mask = np.ones(current_joint_angles.shape[0], dtype=bool)
    retained_mask[removed_indices] = False

    updated_joint_angles = np.concatenate(
        (
            current_joint_angles[retained_mask],
            validated_new_joint_angles,
        ),
        axis=0,
    )
    updated_distances = np.concatenate(
        (
            current_distances[retained_mask],
            validated_new_distances,
        ),
        axis=0,
    )

    return updated_joint_angles, updated_distances, removed_indices


def run_active_learning_step(
    model: nn.Module,
    joint_angles: ArrayLike,
    distances: ArrayLike,
    validation_joint_angles: ArrayLike,
    validation_distances: ArrayLike,
    ground_truth_distance_function: GroundTruthDistanceFunction,
    joint_limits: ArrayLike,
    *,
    number_of_new_samples: int = DEFAULT_BOUNDARY_SAMPLE_COUNT,
    sigma_e: float = DEFAULT_BOUNDARY_SCALE,
    proposal_scale: float = DEFAULT_PROPOSAL_SCALE,
    minimum_uniform_value: float = DEFAULT_MINIMUM_UNIFORM_VALUE,
    maximum_steps: int = DEFAULT_MAXIMUM_STEPS,
    periodic_joints: ArrayLike | None = None,
    epochs: int = 100,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    device: str | torch.device = "cpu",
    sampling_seed: int | None = 0,
    replacement_seed: int | None = 0,
    training_seed: int | None = 0,
) -> ActiveLearningStepResult:
    """경계 sampling, GT labeling, 데이터 교체와 재학습을 한 번 수행한다."""
    current_joint_angles, current_distances = _validated_data_pair(
        joint_angles,
        distances,
        name="current",
    )
    validated_validation_angles, validated_validation_distances = (
        _validated_data_pair(
            validation_joint_angles,
            validation_distances,
            name="validation",
        )
    )
    if (
        validated_validation_angles.shape[1]
        != current_joint_angles.shape[1]
    ):
        raise ValueError(
            "training and validation joint angles must have the same columns"
        )
    if not callable(ground_truth_distance_function):
        raise TypeError("ground_truth_distance_function must be callable")
    if (
        isinstance(number_of_new_samples, bool)
        or not isinstance(number_of_new_samples, (int, np.integer))
    ):
        raise TypeError("number_of_new_samples must be an integer")
    if number_of_new_samples <= 0:
        raise ValueError("number_of_new_samples must be positive")
    if number_of_new_samples > current_joint_angles.shape[0]:
        raise ValueError(
            "number_of_new_samples cannot exceed the training data size"
        )

    sampled_joint_angles = sample_boundary_configurations(
        model=model,
        joint_limits=joint_limits,
        number_of_samples=int(number_of_new_samples),
        sigma_e=sigma_e,
        proposal_scale=proposal_scale,
        minimum_uniform_value=minimum_uniform_value,
        maximum_steps=maximum_steps,
        periodic_joints=periodic_joints,
        device=device,
        seed=sampling_seed,
    ).astype(float)
    if sampled_joint_angles.shape[1] != current_joint_angles.shape[1]:
        raise ValueError(
            "sampled joint angles must have the same columns as training data"
        )

    sampled_distances = np.asarray(
        ground_truth_distance_function(sampled_joint_angles),
        dtype=float,
    )
    expected_distance_shape = (sampled_joint_angles.shape[0], 1)
    if sampled_distances.shape != expected_distance_shape:
        raise ValueError(
            "ground_truth_distance_function must return shape "
            "(number_of_samples, 1)"
        )
    if not np.all(np.isfinite(sampled_distances)):
        raise ValueError(
            "ground_truth_distance_function must return only finite values"
        )

    updated_joint_angles, updated_distances, removed_indices = (
        replace_training_samples(
            joint_angles=current_joint_angles,
            distances=current_distances,
            new_joint_angles=sampled_joint_angles,
            new_distances=sampled_distances,
            seed=replacement_seed,
        )
    )
    training_history = train_model(
        model=model,
        joint_angles=updated_joint_angles,
        target_distances=updated_distances,
        validation_joint_angles=validated_validation_angles,
        validation_target_distances=validated_validation_distances,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        device=device,
        seed=training_seed,
    )

    return ActiveLearningStepResult(
        updated_joint_angles=updated_joint_angles,
        updated_distances=updated_distances,
        new_joint_angles=sampled_joint_angles,
        new_distances=sampled_distances,
        removed_indices=removed_indices,
        training_history=training_history,
    )
