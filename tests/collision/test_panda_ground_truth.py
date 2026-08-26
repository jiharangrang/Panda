"""Panda 외부 장애물과 self-collision의 통합 정답 거리 테스트."""

from collections.abc import Iterator

import numpy as np
import pybullet as pybullet
import pytest

from snu_alcd.collision.panda_ground_truth import (
    closest_panda_collision,
    panda_configuration_collision_distance,
)
from snu_alcd.collision.panda_pybullet import (
    minimum_panda_obstacle_distance,
)
from snu_alcd.collision.panda_self_collision import (
    PANDA_SELF_COLLISION_CONFIGURATION,
    closest_panda_self_collision_point,
)
from snu_alcd.simulation.panda_model import (
    DEFAULT_PANDA_ARM_CONFIGURATION,
    connect_pybullet,
    load_panda,
    reset_panda_arm_configuration,
)
from snu_alcd.simulation.panda_obstacles import (
    PANDA_WORKBENCH_COLLISION_CONFIGURATION,
    load_compound_box_obstacles,
)


@pytest.fixture
def loaded_scene() -> Iterator[tuple[int, tuple[int, ...], int]]:
    """독립된 DIRECT client에 Panda와 기본 외부 장애물을 로딩한다."""
    physics_client_id = connect_pybullet(gui=False)
    panda_body_id = load_panda(physics_client_id)
    obstacle_body_ids = load_compound_box_obstacles(physics_client_id)
    yield panda_body_id, obstacle_body_ids, physics_client_id
    if pybullet.isConnected(physics_client_id):
        pybullet.disconnect(physicsClientId=physics_client_id)


def test_self_collision_example_is_clear_of_external_obstacles(
    loaded_scene: tuple[int, tuple[int, ...], int],
) -> None:
    """고정 self 예제는 외부 물체와 떨어져 있어 충돌 원인이 분리된다."""
    panda_body_id, obstacle_body_ids, physics_client_id = loaded_scene
    reset_panda_arm_configuration(
        panda_body_id,
        PANDA_SELF_COLLISION_CONFIGURATION,
        physics_client_id,
    )

    environment_distance = minimum_panda_obstacle_distance(
        panda_body_id,
        obstacle_body_ids,
        physics_client_id,
    )
    closest_point = closest_panda_collision(
        panda_body_id,
        obstacle_body_ids,
        physics_client_id,
    )

    assert environment_distance > 0.05
    assert closest_point.source == "self"
    assert closest_point.distance < -0.05


@pytest.mark.parametrize(
    ("joint_angles", "expected_source"),
    [
        (DEFAULT_PANDA_ARM_CONFIGURATION, "self"),
        (PANDA_WORKBENCH_COLLISION_CONFIGURATION, "environment"),
        (PANDA_SELF_COLLISION_CONFIGURATION, "self"),
    ],
)
def test_ground_truth_selects_smaller_collision_source(
    loaded_scene: tuple[int, tuple[int, ...], int],
    joint_angles: tuple[float, ...],
    expected_source: str,
) -> None:
    """최종 GT가 외부 거리와 self-distance 중 작은 값을 선택한다."""
    panda_body_id, obstacle_body_ids, physics_client_id = loaded_scene
    reset_panda_arm_configuration(
        panda_body_id,
        joint_angles,
        physics_client_id,
    )
    environment_distance = minimum_panda_obstacle_distance(
        panda_body_id,
        obstacle_body_ids,
        physics_client_id,
    )
    self_distance = closest_panda_self_collision_point(
        panda_body_id,
        physics_client_id,
    ).distance
    closest_point = closest_panda_collision(
        panda_body_id,
        obstacle_body_ids,
        physics_client_id,
    )

    np.testing.assert_allclose(
        closest_point.distance,
        min(environment_distance, self_distance),
    )
    assert closest_point.source == expected_source


def test_configuration_collision_distance_returns_combined_scalar(
    loaded_scene: tuple[int, tuple[int, ...], int],
) -> None:
    """관절각 입력 함수가 외부·self 통합 GT scalar를 반환한다."""
    panda_body_id, obstacle_body_ids, physics_client_id = loaded_scene

    distance = panda_configuration_collision_distance(
        PANDA_SELF_COLLISION_CONFIGURATION,
        panda_body_id,
        obstacle_body_ids,
        physics_client_id,
    )

    assert isinstance(distance, float)
    assert distance < 0.0
