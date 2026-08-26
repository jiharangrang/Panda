"""Panda 7-DoF active learning의 한 회차 데이터 갱신."""

import math
from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch
from numpy.typing import ArrayLike, NDArray
from torch import nn

from snu_alcd.active_learning.boundary_sampling import (
    DEFAULT_BOUNDARY_SCALE,
    DEFAULT_MAXIMUM_STEPS,
    DEFAULT_MINIMUM_UNIFORM_VALUE,
    DEFAULT_PROPOSAL_SCALE,
    sample_boundary_configurations,
)
from snu_alcd.active_learning.trainer import replace_training_samples
from snu_alcd.data.panda_7dof import (
    PANDA_ARM_DOF,
    PANDA_NEAREST_SOURCE_DTYPE,
)


DEFAULT_PANDA_ACTIVE_SAMPLE_COUNT = 100_000
PANDA_COLLISION_SOURCES = frozenset(("environment", "self"))

PandaGroundTruthBatchFunction = Callable[
    [NDArray[np.float64]],
    tuple[ArrayLike, ArrayLike],
]


@dataclass(frozen=True)
class PandaActiveDatasetUpdate:
    """교체된 전체 데이터와 새 경계 표본을 보존한다."""

    updated_joint_angles: NDArray[np.float64]
    updated_distances: NDArray[np.float64]
    updated_nearest_sources: NDArray[np.str_]
    new_joint_angles: NDArray[np.float64]
    new_distances: NDArray[np.float64]
    new_nearest_sources: NDArray[np.str_]
    removed_indices: NDArray[np.int64]
    sampling_seconds: float
    labeling_seconds: float
    replacement_seconds: float


@dataclass(frozen=True)
class PandaActiveDatasetReplacement:
    """이미 라벨링한 경계 표본을 교체한 결과."""

    updated_joint_angles: NDArray[np.float64]
    updated_distances: NDArray[np.float64]
    updated_nearest_sources: NDArray[np.str_]
    removed_indices: NDArray[np.int64]
    replacement_seconds: float


def _validated_positive_integer(value: int, name: str) -> int:
    """표본 수와 MCMC 반복 횟수를 양의 정수로 검증한다."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer")
    if value <= 0:
        raise ValueError(f"{name} must be positive")

    return int(value)


def _validated_joint_limits(joint_limits: ArrayLike) -> NDArray[np.float64]:
    """Panda 팔 관절 한계가 ``(7, 2)``인지 검증한다."""
    limits = np.asarray(joint_limits, dtype=float)
    expected_shape = (PANDA_ARM_DOF, 2)

    if limits.shape != expected_shape:
        raise ValueError(f"joint_limits must have shape {expected_shape}")
    if not np.all(np.isfinite(limits)):
        raise ValueError("joint_limits must contain only finite values")
    if np.any(limits[:, 0] >= limits[:, 1]):
        raise ValueError("each joint minimum must be smaller than its maximum")

    return limits


def _validated_joint_angles(
    joint_angles: ArrayLike,
    joint_limits: NDArray[np.float64],
    *,
    name: str,
) -> NDArray[np.float64]:
    """관절각 batch의 형태·유한성·관절 한계를 검증한다."""
    angles = np.asarray(joint_angles, dtype=float)
    if angles.ndim != 2 or angles.shape[1] != PANDA_ARM_DOF:
        raise ValueError(
            f"{name}_joint_angles must have shape (number_of_samples, 7)"
        )
    if angles.shape[0] == 0:
        raise ValueError(f"{name}_joint_angles must contain at least one row")
    if not np.all(np.isfinite(angles)):
        raise ValueError(f"{name}_joint_angles must contain only finite values")
    if np.any(angles < joint_limits[:, 0]) or np.any(
        angles > joint_limits[:, 1]
    ):
        raise ValueError(f"{name}_joint_angles must stay inside joint_limits")

    return angles


def _validated_distances(
    distances: ArrayLike,
    *,
    number_of_samples: int,
    name: str,
) -> NDArray[np.float64]:
    """signed distance가 관절각과 행이 같은 열 벡터인지 검증한다."""
    distance_array = np.asarray(distances, dtype=float)
    expected_shape = (number_of_samples, 1)

    if distance_array.shape != expected_shape:
        raise ValueError(f"{name}_distances must have shape {expected_shape}")
    if not np.all(np.isfinite(distance_array)):
        raise ValueError(f"{name}_distances must contain only finite values")

    return distance_array


def _validated_nearest_sources(
    nearest_sources: ArrayLike,
    *,
    number_of_samples: int,
    name: str,
) -> NDArray[np.str_]:
    """표본별 최소거리 출처가 Panda source인지 검증한다."""
    source_array = np.asarray(nearest_sources)
    expected_shape = (number_of_samples,)

    if source_array.shape != expected_shape:
        raise ValueError(
            f"{name}_nearest_sources must have shape {expected_shape}"
        )
    if not np.issubdtype(source_array.dtype, np.str_):
        raise TypeError(f"{name}_nearest_sources must contain strings")

    invalid_sources = set(np.unique(source_array)).difference(
        PANDA_COLLISION_SOURCES
    )
    if invalid_sources:
        invalid_names = ", ".join(sorted(invalid_sources))
        raise ValueError(
            f"{name}_nearest_sources contains invalid values: {invalid_names}"
        )

    return source_array.astype(PANDA_NEAREST_SOURCE_DTYPE, copy=False)


def _validated_nonnegative_time(value: float, name: str) -> float:
    """결과에 기록할 단계별 실행 시간이 유효한지 확인한다."""
    validated_value = float(value)
    if not math.isfinite(validated_value) or validated_value < 0.0:
        raise ValueError(f"{name} must be a nonnegative finite value")
    return validated_value


def replace_panda_active_dataset_samples(
    joint_angles: ArrayLike,
    distances: ArrayLike,
    nearest_sources: ArrayLike,
    new_joint_angles: ArrayLike,
    new_distances: ArrayLike,
    new_nearest_sources: ArrayLike,
    joint_limits: ArrayLike,
    *,
    replacement_seed: int | None = 0,
) -> PandaActiveDatasetReplacement:
    """라벨링이 끝난 Panda 경계 표본으로 같은 수의 행을 교체한다."""
    validated_limits = _validated_joint_limits(joint_limits)
    current_joint_angles = _validated_joint_angles(
        joint_angles,
        validated_limits,
        name="current",
    )
    current_distances = _validated_distances(
        distances,
        number_of_samples=current_joint_angles.shape[0],
        name="current",
    )
    current_sources = _validated_nearest_sources(
        nearest_sources,
        number_of_samples=current_joint_angles.shape[0],
        name="current",
    )
    sampled_joint_angles = _validated_joint_angles(
        new_joint_angles,
        validated_limits,
        name="new",
    )
    replacement_count = sampled_joint_angles.shape[0]
    if replacement_count > current_joint_angles.shape[0]:
        raise ValueError("new data cannot exceed the current dataset size")
    sampled_distances = _validated_distances(
        new_distances,
        number_of_samples=replacement_count,
        name="new",
    )
    sampled_sources = _validated_nearest_sources(
        new_nearest_sources,
        number_of_samples=replacement_count,
        name="new",
    )

    replacement_start = perf_counter()
    updated_joint_angles, updated_distances, removed_indices = (
        replace_training_samples(
            joint_angles=current_joint_angles,
            distances=current_distances,
            new_joint_angles=sampled_joint_angles,
            new_distances=sampled_distances,
            seed=replacement_seed,
        )
    )
    retained_mask = np.ones(current_joint_angles.shape[0], dtype=bool)
    retained_mask[removed_indices] = False
    updated_sources = np.concatenate(
        (current_sources[retained_mask], sampled_sources),
        axis=0,
        dtype=PANDA_NEAREST_SOURCE_DTYPE,
    )
    replacement_seconds = perf_counter() - replacement_start

    return PandaActiveDatasetReplacement(
        updated_joint_angles=updated_joint_angles,
        updated_distances=updated_distances,
        updated_nearest_sources=updated_sources,
        removed_indices=removed_indices,
        replacement_seconds=_validated_nonnegative_time(
            replacement_seconds,
            "replacement_seconds",
        ),
    )


def update_panda_active_dataset(
    model: nn.Module,
    joint_angles: ArrayLike,
    distances: ArrayLike,
    nearest_sources: ArrayLike,
    joint_limits: ArrayLike,
    ground_truth_batch_function: PandaGroundTruthBatchFunction,
    *,
    number_of_new_samples: int = DEFAULT_PANDA_ACTIVE_SAMPLE_COUNT,
    sigma_e: float = DEFAULT_BOUNDARY_SCALE,
    proposal_scale: float = DEFAULT_PROPOSAL_SCALE,
    minimum_uniform_value: float = DEFAULT_MINIMUM_UNIFORM_VALUE,
    maximum_steps: int = DEFAULT_MAXIMUM_STEPS,
    device: str | torch.device = "cpu",
    sampling_seed: int | None = 0,
    replacement_seed: int | None = 0,
) -> PandaActiveDatasetUpdate:
    """경계 표본을 GT로 라벨링하고 고정 크기 데이터에 교체한다.

    모델 학습은 수행하지 않는다. ``ground_truth_batch_function``은
    ``(K, 7)`` 관절각을 받아 ``(K, 1)`` 거리와 ``(K,)`` 출처를 반환해야
    한다. Panda 관절은 모두 제한 관절로 취급한다.
    """
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module")
    if not callable(ground_truth_batch_function):
        raise TypeError("ground_truth_batch_function must be callable")

    validated_limits = _validated_joint_limits(joint_limits)
    current_joint_angles = _validated_joint_angles(
        joint_angles,
        validated_limits,
        name="current",
    )
    current_distances = _validated_distances(
        distances,
        number_of_samples=current_joint_angles.shape[0],
        name="current",
    )
    current_sources = _validated_nearest_sources(
        nearest_sources,
        number_of_samples=current_joint_angles.shape[0],
        name="current",
    )
    replacement_count = _validated_positive_integer(
        number_of_new_samples,
        "number_of_new_samples",
    )
    if replacement_count > current_joint_angles.shape[0]:
        raise ValueError(
            "number_of_new_samples cannot exceed the current dataset size"
        )

    sampling_start = perf_counter()
    sampled_joint_angles = sample_boundary_configurations(
        model=model,
        joint_limits=validated_limits,
        number_of_samples=replacement_count,
        sigma_e=sigma_e,
        proposal_scale=proposal_scale,
        minimum_uniform_value=minimum_uniform_value,
        maximum_steps=maximum_steps,
        periodic_joints=np.zeros(PANDA_ARM_DOF, dtype=bool),
        device=device,
        seed=sampling_seed,
    ).astype(float)
    sampling_seconds = perf_counter() - sampling_start
    sampled_joint_angles = _validated_joint_angles(
        sampled_joint_angles,
        validated_limits,
        name="new",
    )

    labeling_start = perf_counter()
    sampled_distances_raw, sampled_sources_raw = ground_truth_batch_function(
        sampled_joint_angles
    )
    labeling_seconds = perf_counter() - labeling_start
    sampled_distances = _validated_distances(
        sampled_distances_raw,
        number_of_samples=replacement_count,
        name="new",
    )
    sampled_sources = _validated_nearest_sources(
        sampled_sources_raw,
        number_of_samples=replacement_count,
        name="new",
    )

    replacement = replace_panda_active_dataset_samples(
        joint_angles=current_joint_angles,
        distances=current_distances,
        nearest_sources=current_sources,
        new_joint_angles=sampled_joint_angles,
        new_distances=sampled_distances,
        new_nearest_sources=sampled_sources,
        joint_limits=validated_limits,
        replacement_seed=replacement_seed,
    )

    return PandaActiveDatasetUpdate(
        updated_joint_angles=replacement.updated_joint_angles,
        updated_distances=replacement.updated_distances,
        updated_nearest_sources=replacement.updated_nearest_sources,
        new_joint_angles=sampled_joint_angles,
        new_distances=sampled_distances,
        new_nearest_sources=sampled_sources,
        removed_indices=replacement.removed_indices,
        sampling_seconds=_validated_nonnegative_time(
            sampling_seconds,
            "sampling_seconds",
        ),
        labeling_seconds=_validated_nonnegative_time(
            labeling_seconds,
            "labeling_seconds",
        ),
        replacement_seconds=replacement.replacement_seconds,
    )
