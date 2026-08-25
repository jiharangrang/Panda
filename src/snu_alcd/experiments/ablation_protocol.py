"""논문식 none/active 및 관절/링크 자세 ablation의 공통 규칙."""

import math
from dataclasses import dataclass
from enum import StrEnum

from snu_alcd.active_learning.boundary_sampling import (
    DEFAULT_BOUNDARY_SAMPLE_COUNT,
    DEFAULT_BOUNDARY_SCALE,
    DEFAULT_MAXIMUM_STEPS,
    DEFAULT_MINIMUM_UNIFORM_VALUE,
    DEFAULT_PROPOSAL_SCALE,
)
from snu_alcd.evaluation.collision_metrics import (
    DEFAULT_NEAR_BOUNDARY_DISTANCE,
)
from snu_alcd.models.joint_nn import DEFAULT_HIDDEN_DIMENSIONS


class ModelRepresentation(StrEnum):
    """Ablation에서 비교할 신경망 입력 표현."""

    JOINT = "joint"
    LINK_POSE = "link_pose"


class TrainingProcedure(StrEnum):
    """논문의 고정 초기 데이터와 active 데이터 갱신 절차."""

    NONE = "none"
    ACTIVE = "active"


def _validated_positive_integer(value: int, *, name: str) -> int:
    """설정값이 bool이 아닌 양의 정수인지 검사한다."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value <= 0:
        raise ValueError(f"{name} must be positive")

    return value


def _validated_nonnegative_integer(value: int, *, name: str) -> int:
    """Seed 설정값이 bool이 아닌 음이 아닌 정수인지 검사한다."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be nonnegative")

    return value


def _validated_positive_float(value: float, *, name: str) -> float:
    """설정값이 유한한 양수인지 검사한다."""
    validated_value = float(value)
    if not math.isfinite(validated_value) or validated_value <= 0.0:
        raise ValueError(f"{name} must be a positive finite value")

    return validated_value


@dataclass(frozen=True)
class AblationCondition:
    """하나의 입력 표현과 하나의 학습 절차 조합."""

    representation: ModelRepresentation
    training_procedure: TrainingProcedure

    def __post_init__(self) -> None:
        if not isinstance(self.representation, ModelRepresentation):
            raise TypeError("representation must be a ModelRepresentation")
        if not isinstance(self.training_procedure, TrainingProcedure):
            raise TypeError(
                "training_procedure must be a TrainingProcedure"
            )

    @property
    def name(self) -> str:
        """결과 폴더와 표에서 사용할 재현 가능한 조건 이름."""
        return f"{self.representation.value}_{self.training_procedure.value}"

    @property
    def uses_fixed_initial_dataset(self) -> bool:
        """논문의 none 절차처럼 초기 데이터만 계속 쓰는지 반환한다."""
        return self.training_procedure is TrainingProcedure.NONE

    @property
    def updates_training_dataset(self) -> bool:
        """논문의 active 절차처럼 경계 표본으로 데이터를 갱신하는지 반환한다."""
        return self.training_procedure is TrainingProcedure.ACTIVE


@dataclass(frozen=True)
class AblationProtocol:
    """네 ablation 조건이 공유하는 데이터, 학습 및 평가 설정."""

    number_of_training_samples: int = 500
    number_of_validation_samples: int = 2_000
    number_of_test_samples: int = 2_000
    initial_epochs: int = 500
    number_of_active_iterations: int = 50
    number_of_replaced_samples: int = DEFAULT_BOUNDARY_SAMPLE_COUNT
    epochs_per_active_iteration: int = 100
    batch_size: int = 500
    learning_rate: float = 5e-4
    near_boundary_distance: float = DEFAULT_NEAR_BOUNDARY_DISTANCE
    hidden_dimensions: tuple[int, ...] = DEFAULT_HIDDEN_DIMENSIONS
    boundary_scale: float = DEFAULT_BOUNDARY_SCALE
    proposal_scale: float = DEFAULT_PROPOSAL_SCALE
    minimum_uniform_value: float = DEFAULT_MINIMUM_UNIFORM_VALUE
    mcmc_steps: int = DEFAULT_MAXIMUM_STEPS
    training_data_random_seed: int = 0
    validation_data_random_seed: int = 1
    test_data_random_seed: int = 2
    model_random_seed: int = 0
    sampling_seed_offset: int = 1_000
    replacement_seed_offset: int = 2_000
    training_seed_offset: int = 3_000

    def __post_init__(self) -> None:
        positive_integer_names = (
            "number_of_training_samples",
            "number_of_validation_samples",
            "number_of_test_samples",
            "initial_epochs",
            "number_of_active_iterations",
            "number_of_replaced_samples",
            "epochs_per_active_iteration",
            "batch_size",
            "mcmc_steps",
        )
        for name in positive_integer_names:
            _validated_positive_integer(getattr(self, name), name=name)

        if self.number_of_replaced_samples > self.number_of_training_samples:
            raise ValueError(
                "number_of_replaced_samples cannot exceed "
                "number_of_training_samples"
            )

        positive_float_names = (
            "learning_rate",
            "near_boundary_distance",
            "boundary_scale",
            "proposal_scale",
        )
        for name in positive_float_names:
            _validated_positive_float(getattr(self, name), name=name)

        minimum_uniform_value = float(self.minimum_uniform_value)
        if (
            not math.isfinite(minimum_uniform_value)
            or not 0.0 <= minimum_uniform_value < 1.0
        ):
            raise ValueError(
                "minimum_uniform_value must be in the range [0, 1)"
            )

        if not self.hidden_dimensions:
            raise ValueError("hidden_dimensions must contain at least one value")
        for dimension in self.hidden_dimensions:
            _validated_positive_integer(dimension, name="hidden_dimension")

        seed_names = (
            "training_data_random_seed",
            "validation_data_random_seed",
            "test_data_random_seed",
            "model_random_seed",
            "sampling_seed_offset",
            "replacement_seed_offset",
            "training_seed_offset",
        )
        for name in seed_names:
            _validated_nonnegative_integer(getattr(self, name), name=name)

    @property
    def total_training_epochs(self) -> int:
        """none과 active 모두에 적용할 동일한 총 epoch 수."""
        return self.initial_epochs + (
            self.number_of_active_iterations
            * self.epochs_per_active_iteration
        )

    def ground_truth_label_count(
        self,
        training_procedure: TrainingProcedure,
    ) -> int:
        """한 절차의 GT 거리 계산 및 labeling 예산을 계산한다."""
        if not isinstance(training_procedure, TrainingProcedure):
            raise TypeError(
                "training_procedure must be a TrainingProcedure"
            )
        if training_procedure is TrainingProcedure.NONE:
            return self.number_of_training_samples

        return self.number_of_training_samples + (
            self.number_of_active_iterations
            * self.number_of_replaced_samples
        )

    def conditions(self) -> tuple[AblationCondition, ...]:
        """관절/링크 자세와 none/active의 네 조합을 고정 순서로 반환한다."""
        return tuple(
            AblationCondition(
                representation=representation,
                training_procedure=training_procedure,
            )
            for representation in ModelRepresentation
            for training_procedure in TrainingProcedure
        )
