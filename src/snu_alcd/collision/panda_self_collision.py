"""Panda 팔과 고정 end-effector의 self-collision 거리 계산."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
import pybullet as pybullet

from snu_alcd.simulation.panda_model import (
    PANDA_ARM_COLLISION_LINK_NAMES,
    PANDA_BASE_COLLISION_LINK_NAME,
    PANDA_END_EFFECTOR_COLLISION_LINK_NAMES,
    PandaCollisionLink,
    get_panda_collision_links,
    reset_panda_collision_configuration,
)


DEFAULT_SELF_DISTANCE_QUERY_LIMIT = 10.0
PANDA_SELF_COLLISION_CONFIGURATION = (
    1.307524292,
    -1.364837010,
    2.905224722,
    -3.058706382,
    0.507474853,
    0.363448656,
    1.929885080,
)
PANDA_EMPIRICALLY_DISABLED_SELF_COLLISION_PAIRS = (
    ("panda_link1", "panda_link3"),
    ("panda_link1", "panda_link4"),
    ("panda_link2", "panda_link4"),
    ("panda_link3", "panda_link5"),
    ("panda_link3", "panda_link6"),
    ("panda_link3", "panda_link7"),
    ("panda_link4", "panda_link6"),
    ("panda_link4", "panda_link7"),
    ("panda_link3", "panda_hand"),
    ("panda_link3", "panda_leftfinger"),
    ("panda_link3", "panda_rightfinger"),
    ("panda_link4", "panda_hand"),
    ("panda_link4", "panda_leftfinger"),
    ("panda_link4", "panda_rightfinger"),
    ("panda_link6", "panda_hand"),
    ("panda_link6", "panda_leftfinger"),
    ("panda_link6", "panda_rightfinger"),
    ("panda_link0", "panda_link2"),
    ("panda_link0", "panda_link3"),
    ("panda_link0", "panda_link4"),
)


@dataclass(frozen=True)
class PandaSelfCollisionPair:
    """명시적인 충돌 정책으로 선택한 Panda 링크 한 쌍."""

    first_link_name: str
    first_link_index: int
    second_link_name: str
    second_link_index: int


@dataclass(frozen=True)
class PandaSelfCollisionClosestPoint:
    """전체 검사 링크 쌍 중 가장 가까운 두 표면점."""

    pair: PandaSelfCollisionPair
    distance: float
    position_on_first_link: tuple[float, float, float]
    position_on_second_link: tuple[float, float, float]


def _validated_query_limit(max_distance: float) -> float:
    """PyBullet closest-point 검색 반경을 검증한다."""
    query_limit = float(max_distance)
    if not np.isfinite(query_limit) or query_limit <= 0.0:
        raise ValueError("max_distance must be a positive finite value")

    return query_limit


def panda_self_collision_candidate_pairs(
    panda_body_id: int,
    physics_client_id: int,
) -> tuple[PandaSelfCollisionPair, ...]:
    """논리적 제외만 적용한 42개 self-collision 후보 쌍을 반환한다."""
    collision_links = get_panda_collision_links(
        panda_body_id,
        physics_client_id,
    )
    links_by_name = {link.name: link for link in collision_links}
    links_by_name[PANDA_BASE_COLLISION_LINK_NAME] = PandaCollisionLink(
        name=PANDA_BASE_COLLISION_LINK_NAME,
        index=-1,
    )

    pair_names: list[tuple[str, str]] = []

    for first_position, first_name in enumerate(
        PANDA_ARM_COLLISION_LINK_NAMES
    ):
        for second_name in PANDA_ARM_COLLISION_LINK_NAMES[
            first_position + 2 :
        ]:
            pair_names.append((first_name, second_name))

    gripper_link_names = PANDA_END_EFFECTOR_COLLISION_LINK_NAMES[1:]
    for upstream_name in PANDA_ARM_COLLISION_LINK_NAMES[:5]:
        for gripper_name in gripper_link_names:
            pair_names.append((upstream_name, gripper_name))

    for gripper_name in gripper_link_names:
        pair_names.append(("panda_link6", gripper_name))

    nonadjacent_base_link_names = (
        PANDA_ARM_COLLISION_LINK_NAMES[1:] + gripper_link_names
    )
    for nonadjacent_link_name in nonadjacent_base_link_names:
        pair_names.append(
            (PANDA_BASE_COLLISION_LINK_NAME, nonadjacent_link_name)
        )

    return tuple(
        PandaSelfCollisionPair(
            first_link_name=first_name,
            first_link_index=links_by_name[first_name].index,
            second_link_name=second_name,
            second_link_index=links_by_name[second_name].index,
        )
        for first_name, second_name in pair_names
    )


def panda_self_collision_pairs(
    panda_body_id: int,
    physics_client_id: int,
) -> tuple[PandaSelfCollisionPair, ...]:
    """경험적 비활성 쌍을 제외한 22개 실제 검사 쌍을 반환한다.

    비활성 목록은 seed 0의 joint-limit uniform 표본 1,000,000개에서
    관통과 전체 최소 쌍 선택이 모두 한 번도 관측되지 않은 20개 쌍이다.
    """
    disabled_pair_names = set(
        PANDA_EMPIRICALLY_DISABLED_SELF_COLLISION_PAIRS
    )
    return tuple(
        pair
        for pair in panda_self_collision_candidate_pairs(
            panda_body_id,
            physics_client_id,
        )
        if (pair.first_link_name, pair.second_link_name)
        not in disabled_pair_names
    )


def _closest_point_for_self_pair(
    panda_body_id: int,
    pair: PandaSelfCollisionPair,
    physics_client_id: int,
    *,
    max_distance: float,
) -> PandaSelfCollisionClosestPoint:
    """동일 Panda body 안의 지정 링크 쌍에서 최소 signed distance를 찾는다."""
    closest_points = pybullet.getClosestPoints(
        bodyA=panda_body_id,
        bodyB=panda_body_id,
        distance=max_distance,
        linkIndexA=pair.first_link_index,
        linkIndexB=pair.second_link_index,
        physicsClientId=physics_client_id,
    )
    if not closest_points:
        raise RuntimeError(
            f"no closest point found for {pair.first_link_name} and "
            f"{pair.second_link_name} within {max_distance} m"
        )

    closest_point = min(closest_points, key=lambda point: float(point[8]))
    return PandaSelfCollisionClosestPoint(
        pair=pair,
        distance=float(closest_point[8]),
        position_on_first_link=tuple(
            float(value) for value in closest_point[5]
        ),
        position_on_second_link=tuple(
            float(value) for value in closest_point[6]
        ),
    )


def pairwise_panda_self_collision_distances(
    panda_body_id: int,
    physics_client_id: int,
    *,
    max_distance: float = DEFAULT_SELF_DISTANCE_QUERY_LIMIT,
) -> NDArray[np.float64]:
    """현재 자세의 활성 22개 self-collision 거리를 반환한다."""
    query_limit = _validated_query_limit(max_distance)
    pairs = panda_self_collision_pairs(panda_body_id, physics_client_id)
    return np.asarray(
        [
            _closest_point_for_self_pair(
                panda_body_id,
                pair,
                physics_client_id,
                max_distance=query_limit,
            ).distance
            for pair in pairs
        ],
        dtype=float,
    )


def closest_panda_self_collision_point(
    panda_body_id: int,
    physics_client_id: int,
    *,
    max_distance: float = DEFAULT_SELF_DISTANCE_QUERY_LIMIT,
) -> PandaSelfCollisionClosestPoint:
    """현재 자세에서 가장 가까운 허용 self 쌍을 반환한다."""
    query_limit = _validated_query_limit(max_distance)
    closest_points = [
        _closest_point_for_self_pair(
            panda_body_id,
            pair,
            physics_client_id,
            max_distance=query_limit,
        )
        for pair in panda_self_collision_pairs(
            panda_body_id,
            physics_client_id,
        )
    ]
    return min(closest_points, key=lambda point: point.distance)


def minimum_panda_self_collision_distance(
    panda_body_id: int,
    physics_client_id: int,
    *,
    max_distance: float = DEFAULT_SELF_DISTANCE_QUERY_LIMIT,
) -> float:
    """현재 자세의 허용된 self-collision 거리 최솟값을 반환한다."""
    return closest_panda_self_collision_point(
        panda_body_id,
        physics_client_id,
        max_distance=max_distance,
    ).distance


def panda_configuration_self_collision_distance(
    joint_angles: ArrayLike,
    panda_body_id: int,
    physics_client_id: int,
    *,
    max_distance: float = DEFAULT_SELF_DISTANCE_QUERY_LIMIT,
) -> float:
    """관절각과 고정 gripper의 self-collision 거리를 반환한다."""
    reset_panda_collision_configuration(
        panda_body_id,
        joint_angles,
        physics_client_id,
    )
    return minimum_panda_self_collision_distance(
        panda_body_id,
        physics_client_id,
        max_distance=max_distance,
    )
