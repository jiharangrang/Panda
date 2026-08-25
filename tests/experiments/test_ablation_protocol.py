"""논문식 2x2 ablation 공통 규칙 테스트."""

import pytest

from snu_alcd.experiments.ablation_protocol import (
    AblationCondition,
    AblationProtocol,
    ModelRepresentation,
    TrainingProcedure,
)


def test_default_protocol_matches_scaled_paper_training_budget() -> None:
    """none과 active에 적용할 총 학습량은 5,500 epoch이다."""
    protocol = AblationProtocol()

    assert protocol.total_training_epochs == 5_500
    assert protocol.near_boundary_distance == pytest.approx(0.1)


def test_default_protocol_generates_exactly_four_unique_conditions() -> None:
    """두 표현과 두 학습 절차의 Cartesian product를 만든다."""
    conditions = AblationProtocol().conditions()

    assert tuple(condition.name for condition in conditions) == (
        "joint_none",
        "joint_active",
        "link_pose_none",
        "link_pose_active",
    )
    assert len(set(conditions)) == 4


def test_none_keeps_initial_dataset_and_active_updates_it() -> None:
    """논문의 none/active 데이터 처리 차이를 조건에 명시한다."""
    none_condition = AblationCondition(
        representation=ModelRepresentation.JOINT,
        training_procedure=TrainingProcedure.NONE,
    )
    active_condition = AblationCondition(
        representation=ModelRepresentation.JOINT,
        training_procedure=TrainingProcedure.ACTIVE,
    )

    assert none_condition.uses_fixed_initial_dataset
    assert not none_condition.updates_training_dataset
    assert not active_condition.uses_fixed_initial_dataset
    assert active_condition.updates_training_dataset


def test_ground_truth_label_budgets_follow_each_training_procedure() -> None:
    """none은 초기 label만, active는 매 회 새 label을 추가한다."""
    protocol = AblationProtocol()

    assert protocol.ground_truth_label_count(TrainingProcedure.NONE) == 500
    assert protocol.ground_truth_label_count(TrainingProcedure.ACTIVE) == 3_000


@pytest.mark.parametrize(
    ("field_name", "invalid_value", "expected_exception"),
    [
        ("number_of_training_samples", 0, ValueError),
        ("initial_epochs", True, TypeError),
        ("learning_rate", 0.0, ValueError),
        ("near_boundary_distance", float("inf"), ValueError),
        ("minimum_uniform_value", 1.0, ValueError),
        ("hidden_dimensions", (), ValueError),
        ("model_random_seed", -1, ValueError),
    ],
)
def test_protocol_rejects_invalid_settings(
    field_name: str,
    invalid_value: object,
    expected_exception: type[Exception],
) -> None:
    """실험 비교를 깨뜨리는 잘못된 설정은 생성 시점에 거부한다."""
    with pytest.raises(expected_exception):
        AblationProtocol(**{field_name: invalid_value})


def test_replacement_count_cannot_exceed_fixed_dataset_size() -> None:
    """한 회차에서 현재 데이터보다 많은 표본을 교체할 수 없다."""
    with pytest.raises(
        ValueError,
        match="number_of_replaced_samples cannot exceed",
    ):
        AblationProtocol(
            number_of_training_samples=49,
            number_of_replaced_samples=50,
        )


def test_condition_requires_defined_enum_values() -> None:
    """오타가 있는 표현 또는 학습 절차 이름을 조용히 허용하지 않는다."""
    with pytest.raises(TypeError, match="representation"):
        AblationCondition(
            representation="joint",  # type: ignore[arg-type]
            training_procedure=TrainingProcedure.NONE,
        )

    with pytest.raises(TypeError, match="training_procedure"):
        AblationCondition(
            representation=ModelRepresentation.JOINT,
            training_procedure="active",  # type: ignore[arg-type]
        )
