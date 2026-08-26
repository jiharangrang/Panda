"""Panda 충돌거리 멀티프로세스 라벨링 테스트."""

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pybullet as pybullet
import pytest

from snu_alcd.data.panda_7dof import (
    calculate_panda_7dof_collision_batch,
    sample_uniform_panda_7dof_joint_angles,
)
from snu_alcd.data.panda_7dof_parallel import (
    MULTIPROCESSING_START_METHOD,
    calculate_panda_7dof_collision_batch_parallel,
)
from snu_alcd.simulation.panda_model import (
    DEFAULT_PANDA_URDF_PATH,
    connect_pybullet,
    get_panda_arm_joint_limits,
    load_panda,
)
from snu_alcd.simulation.panda_obstacles import (
    load_compound_box_obstacles,
)


@pytest.fixture
def loaded_scene() -> Iterator[tuple[int, tuple[int, ...], int]]:
    """직렬 기준값을 계산할 독립 PyBullet 장면을 제공한다."""
    physics_client_id = connect_pybullet(gui=False)
    panda_body_id = load_panda(physics_client_id)
    obstacle_body_ids = load_compound_box_obstacles(physics_client_id)
    yield panda_body_id, obstacle_body_ids, physics_client_id
    if pybullet.isConnected(physics_client_id):
        pybullet.disconnect(physicsClientId=physics_client_id)


def test_parallel_batch_matches_serial_values_and_order(
    loaded_scene: tuple[int, tuple[int, ...], int],
) -> None:
    """두 worker 결과가 직렬 거리·출처와 같은 표본 순서를 보존한다."""
    panda_body_id, obstacle_body_ids, physics_client_id = loaded_scene
    joint_limits = get_panda_arm_joint_limits(
        panda_body_id,
        physics_client_id,
    )
    joint_angles = sample_uniform_panda_7dof_joint_angles(
        num_samples=6,
        joint_limits=joint_limits,
        seed=31,
    )
    expected_distances, expected_sources = (
        calculate_panda_7dof_collision_batch(
            joint_angles,
            panda_body_id,
            obstacle_body_ids,
            physics_client_id,
        )
    )

    actual_distances, actual_sources = (
        calculate_panda_7dof_collision_batch_parallel(
            joint_angles,
            urdf_path=DEFAULT_PANDA_URDF_PATH,
            number_of_workers=2,
        )
    )

    assert MULTIPROCESSING_START_METHOD == "spawn"
    np.testing.assert_array_equal(actual_distances, expected_distances)
    np.testing.assert_array_equal(actual_sources, expected_sources)


@pytest.mark.parametrize(
    ("number_of_workers", "error_type", "message"),
    [
        (True, TypeError, "must be an integer"),
        (1.5, TypeError, "must be an integer"),
        (0, ValueError, "must be positive"),
    ],
)
def test_parallel_batch_rejects_invalid_worker_count(
    number_of_workers: object,
    error_type: type[Exception],
    message: str,
) -> None:
    """잘못된 worker 수는 프로세스를 만들기 전에 거부한다."""
    with pytest.raises(error_type, match=message):
        calculate_panda_7dof_collision_batch_parallel(
            np.zeros((1, 7)),
            urdf_path=DEFAULT_PANDA_URDF_PATH,
            number_of_workers=number_of_workers,  # type: ignore[arg-type]
        )


def test_parallel_batch_rejects_missing_urdf(tmp_path: Path) -> None:
    """모든 worker가 사용할 URDF가 없으면 즉시 중단한다."""
    with pytest.raises(FileNotFoundError, match="Panda URDF does not exist"):
        calculate_panda_7dof_collision_batch_parallel(
            np.zeros((1, 7)),
            urdf_path=tmp_path / "missing.urdf",
            number_of_workers=1,
        )
