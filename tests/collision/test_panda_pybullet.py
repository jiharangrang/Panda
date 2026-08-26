"""PyBullet Panda 팔 링크–box 장애물 signed distance 테스트."""

from collections.abc import Iterator

import numpy as np
import pybullet as pybullet
import pytest

from snu_alcd.collision.panda_pybullet import (
    closest_panda_obstacle_point,
    pairwise_panda_obstacle_distances,
    panda_configuration_obstacle_distance,
)
from snu_alcd.simulation.panda_model import (
    DEFAULT_PANDA_ARM_CONFIGURATION,
    PANDA_MOVING_COLLISION_LINK_NAMES,
    connect_pybullet,
    get_panda_arm_configuration,
    get_panda_collision_links,
    load_panda,
    reset_panda_arm_configuration,
)
from snu_alcd.simulation.panda_obstacles import (
    BLUE_CUBBY_SHELF_OBSTACLE,
    DEFAULT_PANDA_COMPOUND_OBSTACLES,
    PANDA_SHELF_COLLISION_CONFIGURATION,
    PANDA_WORKBENCH_COLLISION_CONFIGURATION,
    RED_WORKBENCH_OBSTACLE,
    load_compound_box_obstacles,
)


@pytest.fixture
def loaded_scene() -> Iterator[tuple[int, tuple[int, ...], int]]:
    """독립된 DIRECT client에 Panda와 기본 compound 장애물을 로딩한다."""
    physics_client_id = connect_pybullet(gui=False)
    panda_body_id = load_panda(physics_client_id)
    obstacle_body_ids = load_compound_box_obstacles(physics_client_id)
    yield panda_body_id, obstacle_body_ids, physics_client_id
    if pybullet.isConnected(physics_client_id):
        pybullet.disconnect(physicsClientId=physics_client_id)


def test_default_obstacles_are_two_static_compound_bodies(
    loaded_scene: tuple[int, tuple[int, ...], int],
) -> None:
    """작업대와 책장이 component 수와 무관하게 body 하나씩 생성된다."""
    _, obstacle_body_ids, physics_client_id = loaded_scene

    assert len(obstacle_body_ids) == 2
    for obstacle, body_id in zip(
        DEFAULT_PANDA_COMPOUND_OBSTACLES,
        obstacle_body_ids,
        strict=True,
    ):
        assert pybullet.getDynamicsInfo(
            body_id,
            -1,
            physicsClientId=physics_client_id,
        )[0] == 0.0
        visual_shapes = pybullet.getVisualShapeData(
            body_id,
            physicsClientId=physics_client_id,
        )
        assert len(visual_shapes) == len(obstacle.components)


def test_workbench_and_cubby_shelf_have_expected_geometry(
    loaded_scene: tuple[int, tuple[int, ...], int],
) -> None:
    """빨간 작업대는 돌출부를, 파란 책장은 3x3 격자와 깊이를 가진다."""
    _, obstacle_body_ids, physics_client_id = loaded_scene

    assert len(RED_WORKBENCH_OBSTACLE.components) == 2
    assert len(BLUE_CUBBY_SHELF_OBSTACLE.components) == 9

    workbench_aabb = pybullet.getAABB(
        obstacle_body_ids[0],
        physicsClientId=physics_client_id,
    )
    shelf_aabb = pybullet.getAABB(
        obstacle_body_ids[1],
        physicsClientId=physics_client_id,
    )
    np.testing.assert_allclose(
        workbench_aabb,
        ((0.15, -0.50, 0.095), (0.95, 0.50, 0.325)),
    )
    np.testing.assert_allclose(
        shelf_aabb,
        ((-0.36, 0.46, 0.14), (0.36, 0.64, 0.86)),
    )


def test_pairwise_distances_include_arm_hand_and_fingers(
    loaded_scene: tuple[int, tuple[int, ...], int],
) -> None:
    """기본 자세에서 움직이는 10개 형상과 장애물 거리를 반환한다."""
    panda_body_id, obstacle_body_ids, physics_client_id = loaded_scene
    reset_panda_arm_configuration(
        panda_body_id,
        DEFAULT_PANDA_ARM_CONFIGURATION,
        physics_client_id,
    )

    distances = pairwise_panda_obstacle_distances(
        panda_body_id,
        obstacle_body_ids,
        physics_client_id,
    )
    closest_point = closest_panda_obstacle_point(
        panda_body_id,
        obstacle_body_ids,
        physics_client_id,
    )

    collision_links = get_panda_collision_links(
        panda_body_id,
        physics_client_id,
    )

    assert distances.shape == (10, 2)
    assert np.all(np.isfinite(distances))
    np.testing.assert_allclose(closest_point.distance, np.min(distances))
    assert tuple(link.name for link in collision_links) == (
        PANDA_MOVING_COLLISION_LINK_NAMES
    )
    assert closest_point.link_name in PANDA_MOVING_COLLISION_LINK_NAMES
    assert closest_point.obstacle_body_id in obstacle_body_ids


def test_default_configuration_has_positive_clearance(
    loaded_scene: tuple[int, tuple[int, ...], int],
) -> None:
    """기본 자세는 두 벽과 떨어져 있어 정답 거리가 양수이다."""
    panda_body_id, obstacle_body_ids, physics_client_id = loaded_scene

    distance = panda_configuration_obstacle_distance(
        DEFAULT_PANDA_ARM_CONFIGURATION,
        panda_body_id,
        obstacle_body_ids,
        physics_client_id,
    )

    assert distance > 0.0
    np.testing.assert_allclose(
        get_panda_arm_configuration(panda_body_id, physics_client_id),
        DEFAULT_PANDA_ARM_CONFIGURATION,
    )


@pytest.mark.parametrize(
    ("joint_angles", "collision_column", "clear_column"),
    [
        (PANDA_WORKBENCH_COLLISION_CONFIGURATION, 0, 1),
        (PANDA_SHELF_COLLISION_CONFIGURATION, 1, 0),
    ],
)
def test_each_compound_obstacle_has_an_independent_collision_example(
    loaded_scene: tuple[int, tuple[int, ...], int],
    joint_angles: tuple[float, ...],
    collision_column: int,
    clear_column: int,
) -> None:
    """작업대와 책장이 각각 독립적으로 음의 관통거리를 만든다."""
    panda_body_id, obstacle_body_ids, physics_client_id = loaded_scene

    distance = panda_configuration_obstacle_distance(
        joint_angles,
        panda_body_id,
        obstacle_body_ids,
        physics_client_id,
    )
    distances = pairwise_panda_obstacle_distances(
        panda_body_id,
        obstacle_body_ids,
        physics_client_id,
    )

    assert distance < 0.0
    assert np.min(distances[:, collision_column]) < 0.0
    assert np.min(distances[:, clear_column]) > 0.0


@pytest.mark.parametrize("max_distance", [0.0, -1.0, np.nan, np.inf])
def test_distance_query_rejects_invalid_search_limit(
    loaded_scene: tuple[int, tuple[int, ...], int],
    max_distance: float,
) -> None:
    """양의 유한값이 아닌 closest-point 검색 반경을 거부한다."""
    panda_body_id, obstacle_body_ids, physics_client_id = loaded_scene

    with pytest.raises(ValueError, match="max_distance"):
        pairwise_panda_obstacle_distances(
            panda_body_id,
            obstacle_body_ids,
            physics_client_id,
            max_distance=max_distance,
        )


def test_distance_query_rejects_empty_obstacle_ids(
    loaded_scene: tuple[int, tuple[int, ...], int],
) -> None:
    """최솟값을 정의할 수 없는 빈 장애물 목록을 거부한다."""
    panda_body_id, _, physics_client_id = loaded_scene

    with pytest.raises(ValueError, match="obstacle_body_ids"):
        pairwise_panda_obstacle_distances(
            panda_body_id,
            [],
            physics_client_id,
        )


def test_load_compound_obstacles_rejects_non_compound_values(
    loaded_scene: tuple[int, tuple[int, ...], int],
) -> None:
    """loader가 CompoundBoxObstacle 이외의 값을 명시적으로 거부한다."""
    _, _, physics_client_id = loaded_scene

    with pytest.raises(TypeError, match="CompoundBoxObstacle"):
        load_compound_box_obstacles(
            physics_client_id,
            ["not-a-compound-obstacle"],  # type: ignore[list-item]
        )
