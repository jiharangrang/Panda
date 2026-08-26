"""PyBullet로 계산하는 Panda 팔 링크와 고정 장애물 사이의 거리."""

from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike, NDArray
import pybullet as pybullet

from snu_alcd.simulation.panda_model import (
    get_panda_collision_links,
    reset_panda_collision_configuration,
)


DEFAULT_DISTANCE_QUERY_LIMIT = 10.0


@dataclass(frozen=True)
class PandaObstacleClosestPoint:
    """전체 링크–장애물 조합 중 가장 가까운 표면점 한 쌍."""

    link_name: str
    link_index: int
    obstacle_body_id: int
    distance: float
    position_on_link: tuple[float, float, float]
    position_on_obstacle: tuple[float, float, float]


def _validated_obstacle_body_ids(
    obstacle_body_ids: Sequence[int],
) -> tuple[int, ...]:
    """하나 이상의 PyBullet obstacle body id를 검증한다."""
    body_ids = tuple(obstacle_body_ids)
    if not body_ids:
        raise ValueError("obstacle_body_ids must contain at least one body id")
    if not all(
        isinstance(body_id, Integral) and not isinstance(body_id, bool)
        for body_id in body_ids
    ):
        raise TypeError("obstacle_body_ids must contain only integer body ids")

    return tuple(int(body_id) for body_id in body_ids)


def _validated_query_limit(max_distance: float) -> float:
    """PyBullet closest-point 검색 반경을 검증한다."""
    query_limit = float(max_distance)
    if not np.isfinite(query_limit) or query_limit <= 0.0:
        raise ValueError("max_distance must be a positive finite value")

    return query_limit


def _closest_point_for_pair(
    panda_body_id: int,
    *,
    link_name: str,
    link_index: int,
    obstacle_body_id: int,
    physics_client_id: int,
    max_distance: float,
) -> PandaObstacleClosestPoint:
    """링크 하나와 장애물 하나의 표면점 중 signed distance 최솟값을 찾는다."""
    closest_points = pybullet.getClosestPoints(
        bodyA=panda_body_id,
        bodyB=obstacle_body_id,
        distance=max_distance,
        linkIndexA=link_index,
        linkIndexB=-1,
        physicsClientId=physics_client_id,
    )
    if not closest_points:
        raise RuntimeError(
            f"no closest point found for {link_name} and obstacle body "
            f"{obstacle_body_id} within {max_distance} m"
        )

    closest_point = min(closest_points, key=lambda point: float(point[8]))
    return PandaObstacleClosestPoint(
        link_name=link_name,
        link_index=link_index,
        obstacle_body_id=obstacle_body_id,
        distance=float(closest_point[8]),
        position_on_link=tuple(float(value) for value in closest_point[5]),
        position_on_obstacle=tuple(float(value) for value in closest_point[6]),
    )


def pairwise_panda_obstacle_distances(
    panda_body_id: int,
    obstacle_body_ids: Sequence[int],
    physics_client_id: int,
    *,
    max_distance: float = DEFAULT_DISTANCE_QUERY_LIMIT,
) -> NDArray[np.float64]:
    """팔, hand, finger와 모든 장애물의 signed distance를 반환한다.

    행은 ``panda_link1 ... panda_link7``, ``panda_hand``, 두 finger 순서고
    열은 ``obstacle_body_ids`` 순서다. 양수는 분리, 음수는 관통이다.
    """
    body_ids = _validated_obstacle_body_ids(obstacle_body_ids)
    query_limit = _validated_query_limit(max_distance)
    links = get_panda_collision_links(panda_body_id, physics_client_id)
    distances = np.empty((len(links), len(body_ids)), dtype=float)

    for link_row, link in enumerate(links):
        for obstacle_column, obstacle_body_id in enumerate(body_ids):
            closest_point = _closest_point_for_pair(
                panda_body_id,
                link_name=link.name,
                link_index=link.index,
                obstacle_body_id=obstacle_body_id,
                physics_client_id=physics_client_id,
                max_distance=query_limit,
            )
            distances[link_row, obstacle_column] = closest_point.distance

    return distances


def closest_panda_obstacle_point(
    panda_body_id: int,
    obstacle_body_ids: Sequence[int],
    physics_client_id: int,
    *,
    max_distance: float = DEFAULT_DISTANCE_QUERY_LIMIT,
) -> PandaObstacleClosestPoint:
    """전체 Panda 움직이는 형상과 장애물 중 최근접점을 반환한다."""
    body_ids = _validated_obstacle_body_ids(obstacle_body_ids)
    query_limit = _validated_query_limit(max_distance)
    links = get_panda_collision_links(panda_body_id, physics_client_id)
    closest_points = [
        _closest_point_for_pair(
            panda_body_id,
            link_name=link.name,
            link_index=link.index,
            obstacle_body_id=obstacle_body_id,
            physics_client_id=physics_client_id,
            max_distance=query_limit,
        )
        for link in links
        for obstacle_body_id in body_ids
    ]

    return min(closest_points, key=lambda point: point.distance)


def minimum_panda_obstacle_distance(
    panda_body_id: int,
    obstacle_body_ids: Sequence[int],
    physics_client_id: int,
    *,
    max_distance: float = DEFAULT_DISTANCE_QUERY_LIMIT,
) -> float:
    """현재 Panda 자세의 링크–장애물 최소 signed distance를 반환한다."""
    return closest_panda_obstacle_point(
        panda_body_id,
        obstacle_body_ids,
        physics_client_id,
        max_distance=max_distance,
    ).distance


def panda_configuration_obstacle_distance(
    joint_angles: ArrayLike,
    panda_body_id: int,
    obstacle_body_ids: Sequence[int],
    physics_client_id: int,
    *,
    max_distance: float = DEFAULT_DISTANCE_QUERY_LIMIT,
) -> float:
    """팔과 고정 gripper를 설정하고 장애물 거리를 반환한다."""
    reset_panda_collision_configuration(
        panda_body_id,
        joint_angles,
        physics_client_id,
    )
    return minimum_panda_obstacle_distance(
        panda_body_id,
        obstacle_body_ids,
        physics_client_id,
        max_distance=max_distance,
    )
