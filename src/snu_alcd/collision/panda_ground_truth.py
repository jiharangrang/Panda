"""Panda 외부 장애물 거리와 self-collision 거리의 최종 결합."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from numpy.typing import ArrayLike

from snu_alcd.collision.panda_pybullet import closest_panda_obstacle_point
from snu_alcd.collision.panda_self_collision import (
    closest_panda_self_collision_point,
)
from snu_alcd.simulation.panda_model import (
    reset_panda_collision_configuration,
)


DEFAULT_GROUND_TRUTH_QUERY_LIMIT = 10.0


@dataclass(frozen=True)
class PandaCollisionClosestPoint:
    """외부 장애물과 self-collision을 합친 최종 최근접 결과."""

    source: Literal["environment", "self"]
    distance: float
    first_link_name: str
    first_link_index: int
    second_entity_name: str
    second_link_index: int | None
    obstacle_body_id: int | None
    position_on_first_link: tuple[float, float, float]
    position_on_second_entity: tuple[float, float, float]


def closest_panda_collision(
    panda_body_id: int,
    obstacle_body_ids: Sequence[int],
    physics_client_id: int,
    *,
    max_distance: float = DEFAULT_GROUND_TRUTH_QUERY_LIMIT,
) -> PandaCollisionClosestPoint:
    """외부 장애물과 self-collision 중 전체 최소거리 정보를 반환한다."""
    obstacle_point = closest_panda_obstacle_point(
        panda_body_id,
        obstacle_body_ids,
        physics_client_id,
        max_distance=max_distance,
    )
    self_point = closest_panda_self_collision_point(
        panda_body_id,
        physics_client_id,
        max_distance=max_distance,
    )

    if obstacle_point.distance <= self_point.distance:
        return PandaCollisionClosestPoint(
            source="environment",
            distance=obstacle_point.distance,
            first_link_name=obstacle_point.link_name,
            first_link_index=obstacle_point.link_index,
            second_entity_name=(
                f"obstacle_body_{obstacle_point.obstacle_body_id}"
            ),
            second_link_index=None,
            obstacle_body_id=obstacle_point.obstacle_body_id,
            position_on_first_link=obstacle_point.position_on_link,
            position_on_second_entity=obstacle_point.position_on_obstacle,
        )

    return PandaCollisionClosestPoint(
        source="self",
        distance=self_point.distance,
        first_link_name=self_point.pair.first_link_name,
        first_link_index=self_point.pair.first_link_index,
        second_entity_name=self_point.pair.second_link_name,
        second_link_index=self_point.pair.second_link_index,
        obstacle_body_id=None,
        position_on_first_link=self_point.position_on_first_link,
        position_on_second_entity=self_point.position_on_second_link,
    )


def minimum_panda_collision_distance(
    panda_body_id: int,
    obstacle_body_ids: Sequence[int],
    physics_client_id: int,
    *,
    max_distance: float = DEFAULT_GROUND_TRUTH_QUERY_LIMIT,
) -> float:
    """현재 자세의 외부·self-collision 통합 정답 거리 최솟값을 반환한다."""
    return closest_panda_collision(
        panda_body_id,
        obstacle_body_ids,
        physics_client_id,
        max_distance=max_distance,
    ).distance


def panda_configuration_collision_distance(
    joint_angles: ArrayLike,
    panda_body_id: int,
    obstacle_body_ids: Sequence[int],
    physics_client_id: int,
    *,
    max_distance: float = DEFAULT_GROUND_TRUTH_QUERY_LIMIT,
) -> float:
    """관절각에서 외부·self-collision을 합친 최종 정답 거리를 계산한다."""
    reset_panda_collision_configuration(
        panda_body_id,
        joint_angles,
        physics_client_id,
    )
    return minimum_panda_collision_distance(
        panda_body_id,
        obstacle_body_ids,
        physics_client_id,
        max_distance=max_distance,
    )
