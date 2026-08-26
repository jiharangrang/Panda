"""무작위 관절각에서 Panda self-collision 42개 쌍을 전수 조사한다."""

import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from numpy.typing import NDArray
import pybullet as pybullet

from snu_alcd.collision.panda_self_collision import (
    DEFAULT_SELF_DISTANCE_QUERY_LIMIT,
    PandaSelfCollisionPair,
    panda_self_collision_candidate_pairs,
)
from snu_alcd.simulation.panda_model import (
    DEFAULT_PANDA_URDF_PATH,
    connect_pybullet,
    get_panda_arm_joint_limits,
    load_panda,
    reset_panda_collision_configuration,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIRECTORY = (
    PROJECT_ROOT / "outputs" / "stage9_self_collision_audit_n10000_seed0"
)
DEFAULT_RANDOM_SEED = 0
DEFAULT_PENETRATION_TOLERANCE = 1.0e-4
DEFAULT_NEAR_BOUNDARY_DISTANCE = 0.01
AUDIT_FILENAME = "self_collision_pair_audit.npz"
SUMMARY_FILENAME = "audit_summary.json"
PAIR_STATISTICS_FILENAME = "pair_statistics.csv"


@dataclass(frozen=True)
class PandaSelfCollisionAuditSettings:
    """한 번의 self-collision 쌍 조사 설정."""

    number_of_samples: int
    random_seed: int = DEFAULT_RANDOM_SEED
    penetration_tolerance: float = DEFAULT_PENETRATION_TOLERANCE
    near_boundary_distance: float = DEFAULT_NEAR_BOUNDARY_DISTANCE
    max_distance: float = DEFAULT_SELF_DISTANCE_QUERY_LIMIT
    progress_interval: int = 1_000

    def __post_init__(self) -> None:
        """표본 수와 거리 임계값을 실행 전에 검증한다."""
        if isinstance(self.number_of_samples, bool) or not isinstance(
            self.number_of_samples,
            (int, np.integer),
        ):
            raise TypeError("number_of_samples must be an integer")
        if self.number_of_samples <= 0:
            raise ValueError("number_of_samples must be positive")
        if isinstance(self.random_seed, bool) or not isinstance(
            self.random_seed,
            (int, np.integer),
        ):
            raise TypeError("random_seed must be an integer")
        if isinstance(self.progress_interval, bool) or not isinstance(
            self.progress_interval,
            (int, np.integer),
        ):
            raise TypeError("progress_interval must be an integer")
        if self.progress_interval < 0:
            raise ValueError("progress_interval must be non-negative")

        penetration_tolerance = float(self.penetration_tolerance)
        if (
            not np.isfinite(penetration_tolerance)
            or penetration_tolerance < 0.0
        ):
            raise ValueError(
                "penetration_tolerance must be a non-negative finite value"
            )

        near_distance = float(self.near_boundary_distance)
        if not np.isfinite(near_distance) or near_distance <= 0.0:
            raise ValueError(
                "near_boundary_distance must be a positive finite value"
            )

        query_limit = float(self.max_distance)
        if not np.isfinite(query_limit) or query_limit <= 0.0:
            raise ValueError("max_distance must be a positive finite value")


@dataclass(frozen=True)
class PandaSelfCollisionAuditRun:
    """조사 배열, 통계와 저장 경로."""

    joint_angles: NDArray[np.float64]
    pair_distances: NDArray[np.float64]
    pair_statistics: tuple[dict[str, object], ...]
    summary: dict[str, object]
    audit_path: Path
    summary_path: Path
    pair_statistics_path: Path


def _output_paths(output_directory: Path) -> tuple[Path, Path, Path]:
    """한 조사에서 생성할 세 파일 경로를 반환한다."""
    return (
        output_directory / AUDIT_FILENAME,
        output_directory / SUMMARY_FILENAME,
        output_directory / PAIR_STATISTICS_FILENAME,
    )


def _check_output_targets(
    output_directory: str | Path,
    *,
    overwrite: bool,
) -> tuple[Path, Path, Path, Path]:
    """출력 파일을 명시적 승인 없이 덮어쓰지 않도록 확인한다."""
    if not isinstance(overwrite, bool):
        raise TypeError("overwrite must be a bool")

    resolved_directory = Path(output_directory).expanduser().resolve()
    audit_path, summary_path, statistics_path = _output_paths(
        resolved_directory
    )
    existing_paths = [
        path
        for path in (audit_path, summary_path, statistics_path)
        if path.exists()
    ]
    if existing_paths and not overwrite:
        existing_names = ", ".join(path.name for path in existing_paths)
        raise FileExistsError(
            "refusing to overwrite existing output files without "
            f"--overwrite: {existing_names}"
        )

    return resolved_directory, audit_path, summary_path, statistics_path


def _pair_distance(
    panda_body_id: int,
    pair: PandaSelfCollisionPair,
    physics_client_id: int,
    *,
    max_distance: float,
) -> float:
    """고정된 한 링크 쌍의 signed distance를 반환한다."""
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

    return min(float(point[8]) for point in closest_points)


def _collect_pair_distances(
    *,
    joint_angles: NDArray[np.float64],
    pairs: tuple[PandaSelfCollisionPair, ...],
    panda_body_id: int,
    physics_client_id: int,
    settings: PandaSelfCollisionAuditSettings,
) -> NDArray[np.float64]:
    """모든 표본과 모든 허용 링크 쌍의 거리 행렬을 계산한다."""
    pair_distances = np.empty(
        (settings.number_of_samples, len(pairs)),
        dtype=float,
    )

    for sample_index, joint_angle in enumerate(joint_angles):
        reset_panda_collision_configuration(
            panda_body_id,
            joint_angle,
            physics_client_id,
        )
        for pair_index, pair in enumerate(pairs):
            pair_distances[sample_index, pair_index] = _pair_distance(
                panda_body_id,
                pair,
                physics_client_id,
                max_distance=settings.max_distance,
            )

        completed_samples = sample_index + 1
        if settings.progress_interval > 0 and (
            completed_samples % settings.progress_interval == 0
            or completed_samples == settings.number_of_samples
        ):
            print(
                f"Progress: {completed_samples}/{settings.number_of_samples}",
                flush=True,
            )

    return pair_distances


def _summarize_pairs(
    *,
    pairs: tuple[PandaSelfCollisionPair, ...],
    pair_distances: NDArray[np.float64],
    settings: PandaSelfCollisionAuditSettings,
) -> tuple[dict[str, object], ...]:
    """각 쌍의 충돌·near·전체 최소 선택 횟수를 계산한다."""
    collision_mask = pair_distances < -settings.penetration_tolerance
    nonpositive_mask = pair_distances <= 0.0
    near_mask = np.abs(pair_distances) <= settings.near_boundary_distance
    nearest_pair_indices = np.argmin(pair_distances, axis=1)
    minimum_sample_indices = np.argmin(pair_distances, axis=0)
    sample_count = settings.number_of_samples

    rows: list[dict[str, object]] = []
    for pair_index, pair in enumerate(pairs):
        collision_count = int(np.sum(collision_mask[:, pair_index]))
        minimum_sample_index = int(minimum_sample_indices[pair_index])
        rows.append(
            {
                "pair_index": pair_index,
                "first_link": pair.first_link_name,
                "second_link": pair.second_link_name,
                "collision_count": collision_count,
                "collision_ratio": collision_count / sample_count,
                "nonpositive_count": int(
                    np.sum(nonpositive_mask[:, pair_index])
                ),
                "near_boundary_count": int(np.sum(near_mask[:, pair_index])),
                "nearest_pair_count": int(
                    np.sum(nearest_pair_indices == pair_index)
                ),
                "minimum_distance_m": float(
                    pair_distances[minimum_sample_index, pair_index]
                ),
                "minimum_sample_index": minimum_sample_index,
            }
        )

    return tuple(rows)


def run_panda_self_collision_audit(
    *,
    settings: PandaSelfCollisionAuditSettings,
    output_directory: str | Path = DEFAULT_OUTPUT_DIRECTORY,
    urdf_path: str | Path | None = None,
    overwrite: bool = False,
) -> PandaSelfCollisionAuditRun:
    """DIRECT 모드에서 uniform 표본을 조사하고 원본과 통계를 저장한다."""
    (
        resolved_directory,
        audit_path,
        summary_path,
        statistics_path,
    ) = _check_output_targets(output_directory, overwrite=overwrite)
    selected_urdf_path = (
        DEFAULT_PANDA_URDF_PATH
        if urdf_path is None
        else Path(urdf_path)
    ).expanduser().resolve()
    if not selected_urdf_path.is_file():
        raise FileNotFoundError(
            f"Panda URDF does not exist: {selected_urdf_path}"
        )
    with selected_urdf_path.open("rb") as urdf_file:
        urdf_sha256 = hashlib.file_digest(urdf_file, "sha256").hexdigest()

    start_time = perf_counter()
    physics_client_id = connect_pybullet(gui=False)
    try:
        panda_body_id = load_panda(
            physics_client_id,
            urdf_path=selected_urdf_path,
        )
        joint_limits = get_panda_arm_joint_limits(
            panda_body_id,
            physics_client_id,
        )
        pairs = panda_self_collision_candidate_pairs(
            panda_body_id,
            physics_client_id,
        )
        random_generator = np.random.default_rng(settings.random_seed)
        joint_angles = random_generator.uniform(
            low=joint_limits[:, 0],
            high=joint_limits[:, 1],
            size=(settings.number_of_samples, joint_limits.shape[0]),
        )
        pair_distances = _collect_pair_distances(
            joint_angles=joint_angles,
            pairs=pairs,
            panda_body_id=panda_body_id,
            physics_client_id=physics_client_id,
            settings=settings,
        )
    finally:
        if pybullet.isConnected(physics_client_id):
            pybullet.disconnect(physicsClientId=physics_client_id)

    elapsed_seconds = perf_counter() - start_time
    pair_statistics = _summarize_pairs(
        pairs=pairs,
        pair_distances=pair_distances,
        settings=settings,
    )
    zero_collision_pairs = [
        f"{row['first_link']} <-> {row['second_link']}"
        for row in pair_statistics
        if row["collision_count"] == 0
    ]
    summary: dict[str, object] = {
        "robot_model": {
            "urdf_path": str(selected_urdf_path),
            "urdf_sha256": urdf_sha256,
        },
        "settings": {
            "number_of_samples": settings.number_of_samples,
            "random_seed": settings.random_seed,
            "penetration_tolerance_m": settings.penetration_tolerance,
            "near_boundary_distance_m": settings.near_boundary_distance,
            "max_distance_m": settings.max_distance,
        },
        "shapes": {
            "joint_angles": list(joint_angles.shape),
            "pair_distances": list(pair_distances.shape),
            "joint_limits": list(joint_limits.shape),
        },
        "number_of_pairs": len(pairs),
        "pairs_with_observed_collision": len(pairs) - len(zero_collision_pairs),
        "pairs_with_zero_observed_collision": len(zero_collision_pairs),
        "zero_observed_collision_pairs": zero_collision_pairs,
        "elapsed_seconds": elapsed_seconds,
        "samples_per_second": settings.number_of_samples / elapsed_seconds,
    }

    resolved_directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        audit_path,
        joint_angles=joint_angles,
        pair_distances=pair_distances,
        first_link_names=np.asarray(
            [pair.first_link_name for pair in pairs],
            dtype=str,
        ),
        second_link_names=np.asarray(
            [pair.second_link_name for pair in pairs],
            dtype=str,
        ),
        joint_limits=joint_limits,
    )
    with statistics_path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=list(pair_statistics[0]),
        )
        writer.writeheader()
        writer.writerows(pair_statistics)
    with summary_path.open("w", encoding="utf-8") as summary_file:
        json.dump(summary, summary_file, indent=2, sort_keys=True)
        summary_file.write("\n")

    return PandaSelfCollisionAuditRun(
        joint_angles=joint_angles,
        pair_distances=pair_distances,
        pair_statistics=pair_statistics,
        summary=summary,
        audit_path=audit_path,
        summary_path=summary_path,
        pair_statistics_path=statistics_path,
    )


def _parse_arguments() -> argparse.Namespace:
    """명령행 실행 설정을 읽는다."""
    parser = argparse.ArgumentParser(
        description="Audit all Panda self-collision pairs with uniform samples."
    )
    parser.add_argument("--num-samples", type=int, required=True)
    parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_SEED)
    parser.add_argument(
        "--penetration-tolerance",
        type=float,
        default=DEFAULT_PENETRATION_TOLERANCE,
    )
    parser.add_argument(
        "--near-distance",
        type=float,
        default=DEFAULT_NEAR_BOUNDARY_DISTANCE,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIRECTORY,
    )
    parser.add_argument(
        "--urdf-path",
        type=Path,
        default=DEFAULT_PANDA_URDF_PATH,
        help="Panda URDF used for every collision query",
    )
    parser.add_argument("--progress-interval", type=int, default=1_000)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    """조사를 실행하고 핵심 결과와 저장 위치를 출력한다."""
    arguments = _parse_arguments()
    settings = PandaSelfCollisionAuditSettings(
        number_of_samples=arguments.num_samples,
        random_seed=arguments.seed,
        penetration_tolerance=arguments.penetration_tolerance,
        near_boundary_distance=arguments.near_distance,
        progress_interval=arguments.progress_interval,
    )
    result = run_panda_self_collision_audit(
        settings=settings,
        output_directory=arguments.output_dir,
        urdf_path=arguments.urdf_path,
        overwrite=arguments.overwrite,
    )

    print(f"Pair-distance matrix shape: {result.pair_distances.shape}")
    print(
        "Pairs with observed collision: "
        f"{result.summary['pairs_with_observed_collision']}"
    )
    print(
        "Pairs with zero observed collision: "
        f"{result.summary['pairs_with_zero_observed_collision']}"
    )
    for pair_name in result.summary["zero_observed_collision_pairs"]:
        print(f"  {pair_name}")
    print(f"Elapsed: {result.summary['elapsed_seconds']:.3f} s")
    print(f"Audit arrays: {result.audit_path}")
    print(f"Pair statistics: {result.pair_statistics_path}")
    print(f"Summary: {result.summary_path}")


if __name__ == "__main__":
    main()
