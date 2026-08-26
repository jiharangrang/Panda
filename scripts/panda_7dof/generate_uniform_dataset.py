"""Panda 7-DoF uniform collision-distance 데이터를 생성하고 저장한다."""

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np
from numpy.typing import NDArray
import pybullet as pybullet

from snu_alcd.collision.panda_ground_truth import (
    DEFAULT_GROUND_TRUTH_QUERY_LIMIT,
)
from snu_alcd.data.panda_7dof import (
    generate_uniform_panda_7dof_dataset,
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


DEFAULT_RANDOM_SEED = 0
DEFAULT_NEAR_BOUNDARY_DISTANCE = 0.1
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIRECTORY = PROJECT_ROOT / "outputs" / "stage9_3_panda_uniform"
DATASET_FILENAME = "uniform_dataset.npz"
SUMMARY_FILENAME = "dataset_summary.json"
HISTOGRAM_FILENAME = "distance_histogram.png"


@dataclass(frozen=True)
class PandaUniformDatasetSettings:
    """한 번의 Panda uniform 데이터 생성 설정."""

    number_of_samples: int
    random_seed: int = DEFAULT_RANDOM_SEED
    near_boundary_distance: float = DEFAULT_NEAR_BOUNDARY_DISTANCE
    max_distance: float = DEFAULT_GROUND_TRUTH_QUERY_LIMIT
    number_of_workers: int = 1

    def __post_init__(self) -> None:
        """실행 전에 표본 수, seed와 거리 설정을 검증한다."""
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
        if isinstance(self.number_of_workers, bool) or not isinstance(
            self.number_of_workers,
            (int, np.integer),
        ):
            raise TypeError("number_of_workers must be an integer")
        if self.number_of_workers <= 0:
            raise ValueError("number_of_workers must be positive")

        near_distance = float(self.near_boundary_distance)
        if not np.isfinite(near_distance) or near_distance <= 0.0:
            raise ValueError(
                "near_boundary_distance must be a positive finite value"
            )

        query_limit = float(self.max_distance)
        if not np.isfinite(query_limit) or query_limit <= 0.0:
            raise ValueError("max_distance must be a positive finite value")


@dataclass(frozen=True)
class PandaUniformDatasetRun:
    """생성된 배열, 요약 정보와 저장 경로."""

    joint_angles: NDArray[np.float64]
    distances: NDArray[np.float64]
    nearest_sources: NDArray[np.str_]
    joint_limits: NDArray[np.float64]
    summary: dict[str, object]
    dataset_path: Path
    summary_path: Path
    histogram_path: Path


def _output_paths(output_directory: Path) -> tuple[Path, Path, Path]:
    """한 run에서 생성할 세 결과 파일 경로를 반환한다."""
    return (
        output_directory / DATASET_FILENAME,
        output_directory / SUMMARY_FILENAME,
        output_directory / HISTOGRAM_FILENAME,
    )


def _check_output_targets(
    output_directory: str | Path,
    *,
    overwrite: bool,
) -> tuple[Path, Path, Path, Path]:
    """출력 경로와 명시적 덮어쓰기 조건을 확인한다."""
    if not isinstance(overwrite, bool):
        raise TypeError("overwrite must be a bool")

    resolved_output_directory = Path(output_directory).expanduser().resolve()
    dataset_path, summary_path, histogram_path = _output_paths(
        resolved_output_directory
    )
    existing_paths = [
        path
        for path in (dataset_path, summary_path, histogram_path)
        if path.exists()
    ]
    if existing_paths and not overwrite:
        existing_names = ", ".join(path.name for path in existing_paths)
        raise FileExistsError(
            "refusing to overwrite existing output files without "
            f"--overwrite: {existing_names}"
        )

    return (
        resolved_output_directory,
        dataset_path,
        summary_path,
        histogram_path,
    )


def summarize_panda_uniform_dataset(
    *,
    settings: PandaUniformDatasetSettings,
    urdf_path: Path,
    urdf_sha256: str,
    elapsed_seconds: float,
    joint_angles: NDArray[np.float64],
    distances: NDArray[np.float64],
    nearest_sources: NDArray[np.str_],
    joint_limits: NDArray[np.float64],
) -> dict[str, object]:
    """저장 데이터의 거리·충돌·출처 통계를 계산한다."""
    distance_vector = distances[:, 0]
    collision_mask = distance_vector <= 0.0
    near_boundary_mask = (
        np.abs(distance_vector) <= settings.near_boundary_distance
    )
    environment_mask = nearest_sources == "environment"
    self_mask = nearest_sources == "self"
    sample_count = int(distance_vector.size)

    return {
        "robot_model": {
            "urdf_path": str(urdf_path),
            "urdf_sha256": urdf_sha256,
        },
        "settings": {
            "number_of_samples": int(settings.number_of_samples),
            "random_seed": int(settings.random_seed),
            "near_boundary_distance_m": float(
                settings.near_boundary_distance
            ),
            "max_distance_m": float(settings.max_distance),
        },
        "execution": {
            "mode": (
                "serial"
                if settings.number_of_workers == 1
                else "multiprocessing"
            ),
            "number_of_workers": int(settings.number_of_workers),
            "multiprocessing_start_method": (
                None
                if settings.number_of_workers == 1
                else MULTIPROCESSING_START_METHOD
            ),
            "elapsed_seconds": float(elapsed_seconds),
            "samples_per_second": float(sample_count / elapsed_seconds),
        },
        "shapes": {
            "joint_angles": list(joint_angles.shape),
            "distances": list(distances.shape),
            "nearest_sources": list(nearest_sources.shape),
            "joint_limits": list(joint_limits.shape),
        },
        "joint_limits_rad": joint_limits.tolist(),
        "distance_m": {
            "minimum": float(np.min(distance_vector)),
            "mean": float(np.mean(distance_vector)),
            "median": float(np.median(distance_vector)),
            "maximum": float(np.max(distance_vector)),
        },
        "collision": {
            "count": int(np.sum(collision_mask)),
            "ratio": float(np.mean(collision_mask)),
        },
        "near_boundary": {
            "count": int(np.sum(near_boundary_mask)),
            "ratio": float(np.mean(near_boundary_mask)),
        },
        "nearest_source_counts": {
            "environment": int(np.sum(environment_mask)),
            "self": int(np.sum(self_mask)),
        },
        "collision_source_counts": {
            "environment": int(np.sum(collision_mask & environment_mask)),
            "self": int(np.sum(collision_mask & self_mask)),
        },
        "sample_count": sample_count,
    }


def plot_panda_distance_histogram(
    distances: NDArray[np.float64],
    *,
    near_boundary_distance: float,
) -> Figure:
    """충돌 경계와 near 영역을 표시한 GT 거리 histogram을 만든다."""
    distance_vector = np.asarray(distances, dtype=float).reshape(-1)
    bin_count = min(50, max(10, int(np.ceil(np.sqrt(distance_vector.size)))))
    figure, axis = plt.subplots(figsize=(8.0, 4.8))

    axis.hist(
        distance_vector,
        bins=bin_count,
        color="tab:blue",
        edgecolor="white",
        alpha=0.85,
    )
    axis.axvspan(
        -near_boundary_distance,
        near_boundary_distance,
        color="tab:orange",
        alpha=0.18,
        label="near-boundary range",
    )
    axis.axvline(
        0.0,
        color="tab:red",
        linewidth=2.0,
        label="collision boundary",
    )
    axis.set_xlabel("Ground-truth signed distance [m]")
    axis.set_ylabel("Sample count")
    axis.set_title("Panda 7-DoF Uniform Dataset Distance Distribution")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    figure.tight_layout()

    return figure


def run_panda_uniform_dataset_generation(
    *,
    settings: PandaUniformDatasetSettings,
    output_directory: str | Path = DEFAULT_OUTPUT_DIRECTORY,
    urdf_path: str | Path | None = None,
    overwrite: bool = False,
) -> PandaUniformDatasetRun:
    """DIRECT 장면에서 데이터를 생성하고 결과 파일을 저장한다."""
    (
        resolved_output_directory,
        dataset_path,
        summary_path,
        histogram_path,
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
        if settings.number_of_workers == 1:
            obstacle_body_ids = load_compound_box_obstacles(
                physics_client_id
            )
            joint_angles, distances, nearest_sources = (
                generate_uniform_panda_7dof_dataset(
                    num_samples=settings.number_of_samples,
                    panda_body_id=panda_body_id,
                    obstacle_body_ids=obstacle_body_ids,
                    physics_client_id=physics_client_id,
                    seed=settings.random_seed,
                    max_distance=settings.max_distance,
                )
            )
        else:
            joint_angles = sample_uniform_panda_7dof_joint_angles(
                num_samples=settings.number_of_samples,
                joint_limits=joint_limits,
                seed=settings.random_seed,
            )
    finally:
        if pybullet.isConnected(physics_client_id):
            pybullet.disconnect(physicsClientId=physics_client_id)

    if settings.number_of_workers > 1:
        distances, nearest_sources = (
            calculate_panda_7dof_collision_batch_parallel(
                joint_angles,
                urdf_path=selected_urdf_path,
                number_of_workers=settings.number_of_workers,
                max_distance=settings.max_distance,
            )
        )

    elapsed_seconds = perf_counter() - start_time
    summary = summarize_panda_uniform_dataset(
        settings=settings,
        urdf_path=selected_urdf_path,
        urdf_sha256=urdf_sha256,
        elapsed_seconds=elapsed_seconds,
        joint_angles=joint_angles,
        distances=distances,
        nearest_sources=nearest_sources,
        joint_limits=joint_limits,
    )
    histogram_figure = plot_panda_distance_histogram(
        distances,
        near_boundary_distance=settings.near_boundary_distance,
    )

    resolved_output_directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        dataset_path,
        joint_angles=joint_angles,
        distances=distances,
        nearest_sources=nearest_sources,
        joint_limits=joint_limits,
    )
    with summary_path.open("w", encoding="utf-8") as summary_file:
        json.dump(summary, summary_file, indent=2, sort_keys=True)
        summary_file.write("\n")
    try:
        histogram_figure.savefig(histogram_path, dpi=160)
    finally:
        plt.close(histogram_figure)

    return PandaUniformDatasetRun(
        joint_angles=joint_angles,
        distances=distances,
        nearest_sources=nearest_sources,
        joint_limits=joint_limits,
        summary=summary,
        dataset_path=dataset_path,
        summary_path=summary_path,
        histogram_path=histogram_path,
    )


def _parse_arguments() -> argparse.Namespace:
    """명령행의 데이터 규모, seed와 출력 설정을 읽는다."""
    parser = argparse.ArgumentParser(
        description="Generate a Panda 7-DoF uniform collision-distance dataset."
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        required=True,
        help="number of joint configurations to generate",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_RANDOM_SEED,
        help="uniform sampling random seed",
    )
    parser.add_argument(
        "--near-distance",
        type=float,
        default=DEFAULT_NEAR_BOUNDARY_DISTANCE,
        help="absolute distance threshold for near-boundary statistics [m]",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIRECTORY,
        help="directory for the dataset, summary, and histogram",
    )
    parser.add_argument(
        "--urdf-path",
        type=Path,
        default=DEFAULT_PANDA_URDF_PATH,
        help="Panda URDF used for every collision query",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="independent PyBullet worker processes (default: 1)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="allow replacing the three generated output files",
    )
    return parser.parse_args()


def main() -> None:
    """명령행 설정으로 데이터 생성·저장 결과를 출력한다."""
    arguments = _parse_arguments()
    settings = PandaUniformDatasetSettings(
        number_of_samples=arguments.num_samples,
        random_seed=arguments.seed,
        near_boundary_distance=arguments.near_distance,
        number_of_workers=arguments.workers,
    )
    result = run_panda_uniform_dataset_generation(
        settings=settings,
        output_directory=arguments.output_dir,
        urdf_path=arguments.urdf_path,
        overwrite=arguments.overwrite,
    )

    collision_summary = result.summary["collision"]
    near_summary = result.summary["near_boundary"]
    print(f"joint angles: {result.joint_angles.shape}")
    print(f"distances: {result.distances.shape}")
    print(f"nearest sources: {result.nearest_sources.shape}")
    print(f"collision samples: {collision_summary}")
    print(f"near-boundary samples: {near_summary}")
    print(f"execution: {result.summary['execution']}")
    print(f"dataset: {result.dataset_path}")
    print(f"summary: {result.summary_path}")
    print(f"histogram: {result.histogram_path}")


if __name__ == "__main__":
    main()
