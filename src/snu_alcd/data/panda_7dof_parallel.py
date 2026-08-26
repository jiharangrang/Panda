"""독립 PyBullet 프로세스로 Panda 충돌거리 batch를 병렬 계산한다."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import multiprocessing
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray
import pybullet as pybullet

from snu_alcd.collision.panda_ground_truth import (
    DEFAULT_GROUND_TRUTH_QUERY_LIMIT,
)
from snu_alcd.data.panda_7dof import (
    PANDA_ARM_DOF,
    calculate_panda_7dof_collision_batch,
)
from snu_alcd.simulation.panda_model import connect_pybullet, load_panda
from snu_alcd.simulation.panda_obstacles import (
    load_compound_box_obstacles,
)


MULTIPROCESSING_START_METHOD = "spawn"


@dataclass(frozen=True)
class _PandaCollisionChunkTask:
    """한 worker가 처리할 연속 관절각 chunk와 장면 설정."""

    chunk_index: int
    joint_angles: NDArray[np.float64]
    urdf_path: str
    max_distance: float


@dataclass(frozen=True)
class _PandaCollisionChunkResult:
    """원래 순서로 병합할 chunk index와 거리 계산 결과."""

    chunk_index: int
    distances: NDArray[np.float64]
    nearest_sources: NDArray[np.str_]


def _validated_worker_count(number_of_workers: int) -> int:
    """worker 수가 양의 정수인지 확인한다."""
    if isinstance(number_of_workers, bool) or not isinstance(
        number_of_workers,
        (int, np.integer),
    ):
        raise TypeError("number_of_workers must be an integer")
    if number_of_workers <= 0:
        raise ValueError("number_of_workers must be positive")

    return int(number_of_workers)


def _validated_joint_angle_batch(
    joint_angles: ArrayLike,
) -> NDArray[np.float64]:
    """병렬 분할 전에 유한한 ``(N, 7)`` 관절각인지 확인한다."""
    angles = np.asarray(joint_angles, dtype=float)
    expected_columns = PANDA_ARM_DOF

    if angles.ndim != 2 or angles.shape[1] != expected_columns:
        raise ValueError(
            "joint_angles must have shape (number_of_samples, 7)"
        )
    if angles.shape[0] == 0:
        raise ValueError("joint_angles must contain at least one sample")
    if not np.all(np.isfinite(angles)):
        raise ValueError("joint_angles must contain only finite values")

    return angles


def _resolved_urdf_path(urdf_path: str | Path) -> Path:
    """각 worker가 공통으로 로딩할 URDF 경로를 검증한다."""
    resolved_path = Path(urdf_path).expanduser().resolve()
    if not resolved_path.is_file():
        raise FileNotFoundError(f"Panda URDF does not exist: {resolved_path}")

    return resolved_path


def _validated_max_distance(max_distance: float) -> float:
    """PyBullet 최근접점 탐색 반경을 검증한다."""
    distance = float(max_distance)
    if not np.isfinite(distance) or distance <= 0.0:
        raise ValueError("max_distance must be a positive finite value")

    return distance


def _calculate_collision_chunk(
    task: _PandaCollisionChunkTask,
) -> _PandaCollisionChunkResult:
    """별도 프로세스에서 장면을 만들고 한 chunk의 GT를 계산한다."""
    physics_client_id = connect_pybullet(gui=False)
    try:
        panda_body_id = load_panda(
            physics_client_id,
            urdf_path=task.urdf_path,
        )
        obstacle_body_ids = load_compound_box_obstacles(physics_client_id)
        distances, nearest_sources = calculate_panda_7dof_collision_batch(
            task.joint_angles,
            panda_body_id,
            obstacle_body_ids,
            physics_client_id,
            max_distance=task.max_distance,
        )
    finally:
        if pybullet.isConnected(physics_client_id):
            pybullet.disconnect(physicsClientId=physics_client_id)

    return _PandaCollisionChunkResult(
        chunk_index=task.chunk_index,
        distances=distances,
        nearest_sources=nearest_sources,
    )


def calculate_panda_7dof_collision_batch_parallel(
    joint_angles: ArrayLike,
    *,
    urdf_path: str | Path,
    number_of_workers: int,
    max_distance: float = DEFAULT_GROUND_TRUTH_QUERY_LIMIT,
) -> tuple[NDArray[np.float64], NDArray[np.str_]]:
    """관절각을 연속 chunk로 나눠 독립 프로세스에서 GT를 계산한다.

    부모가 만든 관절각 순서를 유지하며, 각 worker는 자체 PyBullet DIRECT
    client와 Panda·장애물 장면을 사용한다. macOS와 Linux에서 같은 안전한
    동작을 위해 ``spawn`` 시작 방식을 명시한다.
    """
    angles = _validated_joint_angle_batch(joint_angles)
    worker_count = min(
        _validated_worker_count(number_of_workers),
        angles.shape[0],
    )
    selected_urdf_path = _resolved_urdf_path(urdf_path)
    query_limit = _validated_max_distance(max_distance)
    chunks = np.array_split(angles, worker_count, axis=0)
    tasks = tuple(
        _PandaCollisionChunkTask(
            chunk_index=chunk_index,
            joint_angles=np.ascontiguousarray(chunk),
            urdf_path=str(selected_urdf_path),
            max_distance=query_limit,
        )
        for chunk_index, chunk in enumerate(chunks)
    )

    multiprocessing_context = multiprocessing.get_context(
        MULTIPROCESSING_START_METHOD
    )
    with ProcessPoolExecutor(
        max_workers=worker_count,
        mp_context=multiprocessing_context,
    ) as executor:
        results = tuple(executor.map(_calculate_collision_chunk, tasks))

    expected_indices = tuple(range(worker_count))
    actual_indices = tuple(result.chunk_index for result in results)
    if actual_indices != expected_indices:
        raise RuntimeError("parallel collision chunks returned out of order")

    return (
        np.concatenate(
            [result.distances for result in results],
            axis=0,
        ),
        np.concatenate(
            [result.nearest_sources for result in results],
            axis=0,
        ),
    )
