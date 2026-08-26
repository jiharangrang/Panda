"""Panda 비인접 팔 링크 self-collision 거리 테스트."""

from collections.abc import Iterator

import numpy as np
import pybullet as pybullet
import pytest

from snu_alcd.collision.panda_self_collision import (
    PANDA_SELF_COLLISION_CONFIGURATION,
    closest_panda_self_collision_point,
    pairwise_panda_self_collision_distances,
    panda_configuration_self_collision_distance,
    panda_self_collision_pairs,
)
from snu_alcd.simulation.panda_model import (
    DEFAULT_PANDA_ARM_CONFIGURATION,
    connect_pybullet,
    load_panda,
    reset_panda_arm_configuration,
)


@pytest.fixture
def loaded_panda() -> Iterator[tuple[int, int]]:
    """독립된 DIRECT client에 Panda만 로딩한다."""
    physics_client_id = connect_pybullet(gui=False)
    panda_body_id = load_panda(physics_client_id)
    yield panda_body_id, physics_client_id
    if pybullet.isConnected(physics_client_id):
        pybullet.disconnect(physicsClientId=physics_client_id)


def test_self_collision_pairs_follow_end_effector_group_policy(
    loaded_panda: tuple[int, int],
) -> None:
    """내부 강체 쌍은 빼고 상류 팔·base 쌍만 추가한다."""
    panda_body_id, physics_client_id = loaded_panda

    pairs = panda_self_collision_pairs(panda_body_id, physics_client_id)
    name_pairs = {
        (pair.first_link_name, pair.second_link_name) for pair in pairs
    }
    end_effector_names = {
        "panda_link7",
        "panda_hand",
        "panda_leftfinger",
        "panda_rightfinger",
    }
    internal_pairs = {
        tuple(sorted((first_name, second_name)))
        for first_name in end_effector_names
        for second_name in end_effector_names
        if first_name != second_name
    }
    normalized_pairs = {
        tuple(sorted((first_name, second_name)))
        for first_name, second_name in name_pairs
    }

    assert len(pairs) == 42
    assert len(name_pairs) == 42
    assert normalized_pairs.isdisjoint(internal_pairs)
    assert ("panda_link1", "panda_link2") not in name_pairs
    assert ("panda_link6", "panda_link7") not in name_pairs
    assert ("panda_link6", "panda_hand") in name_pairs
    assert ("panda_link1", "panda_leftfinger") in name_pairs
    assert ("panda_link0", "panda_link1") not in name_pairs
    assert ("panda_link0", "panda_link2") in name_pairs
    assert ("panda_link0", "panda_link6") in name_pairs
    assert ("panda_link0", "panda_rightfinger") in name_pairs
    assert pairs[0].first_link_name == "panda_link1"
    assert pairs[0].second_link_name == "panda_link3"
    assert pairs[-1].first_link_name == "panda_link0"
    assert pairs[-1].second_link_name == "panda_rightfinger"


def test_default_configuration_has_positive_self_clearance(
    loaded_panda: tuple[int, int],
) -> None:
    """기본 자세의 허용된 42개 링크 쌍은 모두 분리되어 있다."""
    panda_body_id, physics_client_id = loaded_panda
    reset_panda_arm_configuration(
        panda_body_id,
        DEFAULT_PANDA_ARM_CONFIGURATION,
        physics_client_id,
    )

    distances = pairwise_panda_self_collision_distances(
        panda_body_id,
        physics_client_id,
    )
    closest_point = closest_panda_self_collision_point(
        panda_body_id,
        physics_client_id,
    )

    assert distances.shape == (42,)
    assert np.all(np.isfinite(distances))
    assert np.all(distances > 0.0)
    np.testing.assert_allclose(closest_point.distance, np.min(distances))
    assert closest_point.pair.first_link_name == "panda_link5"
    assert closest_point.pair.second_link_name == "panda_link7"


def test_self_collision_example_has_negative_base_link5_distance(
    loaded_panda: tuple[int, int],
) -> None:
    """고정 예제에서 base-link5가 self-collision 최솟값을 만든다."""
    panda_body_id, physics_client_id = loaded_panda

    distance = panda_configuration_self_collision_distance(
        PANDA_SELF_COLLISION_CONFIGURATION,
        panda_body_id,
        physics_client_id,
    )
    closest_point = closest_panda_self_collision_point(
        panda_body_id,
        physics_client_id,
    )

    assert distance < -0.05
    assert closest_point.pair.first_link_name == "panda_link0"
    assert closest_point.pair.second_link_name == "panda_link5"


@pytest.mark.parametrize("max_distance", [0.0, -1.0, np.nan, np.inf])
def test_self_collision_rejects_invalid_search_limit(
    loaded_panda: tuple[int, int],
    max_distance: float,
) -> None:
    """양의 유한값이 아닌 self closest-point 검색 반경을 거부한다."""
    panda_body_id, physics_client_id = loaded_panda

    with pytest.raises(ValueError, match="max_distance"):
        pairwise_panda_self_collision_distances(
            panda_body_id,
            physics_client_id,
            max_distance=max_distance,
        )
