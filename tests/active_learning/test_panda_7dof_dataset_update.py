"""Panda 7-DoF active learning의 한 회차 데이터 갱신 테스트."""

import numpy as np
import pytest
import torch
from torch import Tensor, nn

from snu_alcd.active_learning.panda_7dof import (
    DEFAULT_PANDA_ACTIVE_SAMPLE_COUNT,
    replace_panda_active_dataset_samples,
    update_panda_active_dataset,
)


class FirstJointBoundaryModel(nn.Module):
    """첫 번째 관절각이 0일 때 예측 거리가 0인 모델."""

    def forward(self, joint_angles: Tensor) -> Tensor:
        return joint_angles[:, :1]


def _joint_limits() -> np.ndarray:
    """테스트용 대칭 Panda 관절 한계를 반환한다."""
    return np.tile(np.array([[-1.0, 1.0]]), (7, 1))


def _current_dataset(
    sample_count: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """행 정렬 여부를 확인하기 쉬운 Panda 형식 데이터를 만든다."""
    first_joint = np.linspace(-0.8, 0.8, sample_count)
    joint_angles = np.zeros((sample_count, 7), dtype=float)
    joint_angles[:, 0] = first_joint
    joint_angles[:, 1] = np.arange(sample_count) / 10.0
    distances = first_joint.reshape(-1, 1)
    nearest_sources = np.where(
        np.arange(sample_count) % 2 == 0,
        "environment",
        "self",
    )
    return joint_angles, distances, nearest_sources


def _fake_ground_truth(
    joint_angles: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """두 관절의 합을 거리로 사용해 새 행의 정렬을 추적한다."""
    distances = joint_angles[:, :1] + joint_angles[:, 1:2]
    nearest_sources = np.where(
        distances[:, 0] < 0.0,
        "self",
        "environment",
    )
    return distances, nearest_sources


def test_paper_default_replaces_one_tenth_of_a_million_rows() -> None:
    """논문 Table I의 Panda active 갱신 크기 기본값을 고정한다."""
    assert DEFAULT_PANDA_ACTIVE_SAMPLE_COUNT == 100_000


def test_update_samples_labels_and_replaces_aligned_panda_rows() -> None:
    """경계 표본의 세 배열을 한 행 단위로 함께 교체한다."""
    joint_angles, distances, nearest_sources = _current_dataset()
    original_joint_angles = joint_angles.copy()
    original_distances = distances.copy()
    original_sources = nearest_sources.copy()
    model = FirstJointBoundaryModel()
    model.train()

    result = update_panda_active_dataset(
        model=model,
        joint_angles=joint_angles,
        distances=distances,
        nearest_sources=nearest_sources,
        joint_limits=_joint_limits(),
        ground_truth_batch_function=_fake_ground_truth,
        number_of_new_samples=3,
        maximum_steps=8,
        sampling_seed=11,
        replacement_seed=13,
    )

    assert result.updated_joint_angles.shape == (8, 7)
    assert result.updated_distances.shape == (8, 1)
    assert result.updated_nearest_sources.shape == (8,)
    assert result.new_joint_angles.shape == (3, 7)
    assert result.new_distances.shape == (3, 1)
    assert result.new_nearest_sources.shape == (3,)
    assert result.removed_indices.shape == (3,)
    np.testing.assert_array_equal(
        result.updated_joint_angles[-3:],
        result.new_joint_angles,
    )
    np.testing.assert_array_equal(
        result.updated_distances[-3:],
        result.new_distances,
    )
    np.testing.assert_array_equal(
        result.updated_nearest_sources[-3:],
        result.new_nearest_sources,
    )
    np.testing.assert_allclose(
        result.new_distances,
        result.new_joint_angles[:, :1] + result.new_joint_angles[:, 1:2],
    )
    assert set(result.new_nearest_sources) <= {"environment", "self"}
    assert model.training
    assert result.sampling_seconds >= 0.0
    assert result.labeling_seconds >= 0.0
    assert result.replacement_seconds >= 0.0
    np.testing.assert_array_equal(joint_angles, original_joint_angles)
    np.testing.assert_array_equal(distances, original_distances)
    np.testing.assert_array_equal(nearest_sources, original_sources)


def test_retained_rows_keep_their_original_distance_and_source() -> None:
    """제거되지 않은 기존 행의 세 배열 관계를 보존한다."""
    joint_angles, distances, nearest_sources = _current_dataset()

    result = update_panda_active_dataset(
        model=FirstJointBoundaryModel(),
        joint_angles=joint_angles,
        distances=distances,
        nearest_sources=nearest_sources,
        joint_limits=_joint_limits(),
        ground_truth_batch_function=_fake_ground_truth,
        number_of_new_samples=2,
        maximum_steps=2,
        sampling_seed=17,
        replacement_seed=19,
    )

    retained_mask = np.ones(joint_angles.shape[0], dtype=bool)
    retained_mask[result.removed_indices] = False
    retained_count = int(np.sum(retained_mask))
    np.testing.assert_array_equal(
        result.updated_joint_angles[:retained_count],
        joint_angles[retained_mask],
    )
    np.testing.assert_array_equal(
        result.updated_distances[:retained_count],
        distances[retained_mask],
    )
    np.testing.assert_array_equal(
        result.updated_nearest_sources[:retained_count],
        nearest_sources[retained_mask],
    )


def test_labeled_replacement_keeps_three_arrays_row_aligned() -> None:
    """분리된 runner가 라벨링 후 세 배열을 같은 index로 교체한다."""
    joint_angles, distances, nearest_sources = _current_dataset()
    new_joint_angles = np.zeros((3, 7), dtype=float)
    new_joint_angles[:, 0] = np.array([-0.3, 0.0, 0.3])
    new_joint_angles[:, 1] = np.array([0.1, 0.2, 0.3])
    new_distances, new_sources = _fake_ground_truth(new_joint_angles)

    result = replace_panda_active_dataset_samples(
        joint_angles=joint_angles,
        distances=distances,
        nearest_sources=nearest_sources,
        new_joint_angles=new_joint_angles,
        new_distances=new_distances,
        new_nearest_sources=new_sources,
        joint_limits=_joint_limits(),
        replacement_seed=43,
    )

    assert result.updated_joint_angles.shape == (8, 7)
    np.testing.assert_array_equal(
        result.updated_joint_angles[-3:],
        new_joint_angles,
    )
    np.testing.assert_array_equal(
        result.updated_distances[-3:],
        new_distances,
    )
    np.testing.assert_array_equal(
        result.updated_nearest_sources[-3:],
        new_sources,
    )
    assert result.removed_indices.shape == (3,)
    assert result.replacement_seconds >= 0.0


def test_update_is_reproducible_with_fixed_sampling_and_replacement_seeds() -> None:
    """같은 두 seed는 같은 경계 표본과 제거 index를 만든다."""
    joint_angles, distances, nearest_sources = _current_dataset()
    keyword_arguments = {
        "model": FirstJointBoundaryModel(),
        "joint_angles": joint_angles,
        "distances": distances,
        "nearest_sources": nearest_sources,
        "joint_limits": _joint_limits(),
        "ground_truth_batch_function": _fake_ground_truth,
        "number_of_new_samples": 3,
        "maximum_steps": 5,
        "sampling_seed": 23,
        "replacement_seed": 29,
    }

    first_result = update_panda_active_dataset(**keyword_arguments)
    second_result = update_panda_active_dataset(**keyword_arguments)

    np.testing.assert_array_equal(
        first_result.new_joint_angles,
        second_result.new_joint_angles,
    )
    np.testing.assert_array_equal(
        first_result.removed_indices,
        second_result.removed_indices,
    )
    np.testing.assert_array_equal(
        first_result.updated_nearest_sources,
        second_result.updated_nearest_sources,
    )


def test_ground_truth_function_receives_float64_k_by_seven_batch() -> None:
    """Panda GT 연결부의 입력 shape와 dtype 계약을 고정한다."""
    joint_angles, distances, nearest_sources = _current_dataset()
    received_batches: list[np.ndarray] = []

    def recording_ground_truth(
        sampled_joint_angles: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        received_batches.append(sampled_joint_angles.copy())
        return _fake_ground_truth(sampled_joint_angles)

    update_panda_active_dataset(
        model=FirstJointBoundaryModel(),
        joint_angles=joint_angles,
        distances=distances,
        nearest_sources=nearest_sources,
        joint_limits=_joint_limits(),
        ground_truth_batch_function=recording_ground_truth,
        number_of_new_samples=4,
        maximum_steps=1,
    )

    assert len(received_batches) == 1
    assert received_batches[0].shape == (4, 7)
    assert received_batches[0].dtype == np.float64


def test_too_many_new_samples_are_rejected_before_ground_truth_labeling() -> None:
    """과도한 교체 요청은 sampling과 GT 호출 전에 거부한다."""
    joint_angles, distances, nearest_sources = _current_dataset(sample_count=3)
    ground_truth_was_called = False

    def ground_truth(_joint_angles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        nonlocal ground_truth_was_called
        ground_truth_was_called = True
        return np.zeros((4, 1)), np.full(4, "self")

    with pytest.raises(ValueError, match="cannot exceed"):
        update_panda_active_dataset(
            model=FirstJointBoundaryModel(),
            joint_angles=joint_angles,
            distances=distances,
            nearest_sources=nearest_sources,
            joint_limits=_joint_limits(),
            ground_truth_batch_function=ground_truth,
            number_of_new_samples=4,
            maximum_steps=1,
        )

    assert not ground_truth_was_called


@pytest.mark.parametrize(
    ("ground_truth_function", "error_type", "message"),
    [
        (
            lambda angles: (
                np.zeros(angles.shape[0]),
                np.full(angles.shape[0], "self"),
            ),
            ValueError,
            "new_distances must have shape",
        ),
        (
            lambda angles: (
                np.zeros((angles.shape[0], 1)),
                np.full((angles.shape[0], 1), "self"),
            ),
            ValueError,
            "new_nearest_sources must have shape",
        ),
        (
            lambda angles: (
                np.zeros((angles.shape[0], 1)),
                np.full(angles.shape[0], "environmental"),
            ),
            ValueError,
            "invalid values",
        ),
    ],
)
def test_invalid_ground_truth_outputs_are_rejected(
    ground_truth_function: object,
    error_type: type[Exception],
    message: str,
) -> None:
    """GT 거리·출처가 Panda batch 계약을 어기면 교체하지 않는다."""
    joint_angles, distances, nearest_sources = _current_dataset()

    with pytest.raises(error_type, match=message):
        update_panda_active_dataset(
            model=FirstJointBoundaryModel(),
            joint_angles=joint_angles,
            distances=distances,
            nearest_sources=nearest_sources,
            joint_limits=_joint_limits(),
            ground_truth_batch_function=ground_truth_function,  # type: ignore[arg-type]
            number_of_new_samples=2,
            maximum_steps=1,
        )


@pytest.mark.parametrize(
    ("joint_angles", "distances", "nearest_sources", "message"),
    [
        (
            np.zeros((4, 6)),
            np.zeros((4, 1)),
            np.full(4, "self"),
            "current_joint_angles must have shape",
        ),
        (
            np.zeros((4, 7)),
            np.zeros(4),
            np.full(4, "self"),
            "current_distances must have shape",
        ),
        (
            np.zeros((4, 7)),
            np.zeros((4, 1)),
            np.full(3, "self"),
            "current_nearest_sources must have shape",
        ),
    ],
)
def test_invalid_current_dataset_shapes_are_rejected(
    joint_angles: np.ndarray,
    distances: np.ndarray,
    nearest_sources: np.ndarray,
    message: str,
) -> None:
    """세 배열의 행 수와 Panda 열 수가 맞지 않으면 거부한다."""
    with pytest.raises(ValueError, match=message):
        update_panda_active_dataset(
            model=FirstJointBoundaryModel(),
            joint_angles=joint_angles,
            distances=distances,
            nearest_sources=nearest_sources,
            joint_limits=_joint_limits(),
            ground_truth_batch_function=_fake_ground_truth,
            number_of_new_samples=2,
            maximum_steps=1,
        )


def test_current_joint_angles_outside_limits_are_rejected() -> None:
    """관절 한계 밖 표본은 sampling 전에 거부한다."""
    joint_angles, distances, nearest_sources = _current_dataset()
    joint_angles[0, 3] = 1.1

    with pytest.raises(ValueError, match="inside joint_limits"):
        update_panda_active_dataset(
            model=FirstJointBoundaryModel(),
            joint_angles=joint_angles,
            distances=distances,
            nearest_sources=nearest_sources,
            joint_limits=_joint_limits(),
            ground_truth_batch_function=_fake_ground_truth,
            number_of_new_samples=2,
            maximum_steps=1,
        )
