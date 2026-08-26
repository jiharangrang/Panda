"""Panda 7-DoF uniform 데이터 저장 스크립트 테스트."""

import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import matplotlib.image as mpimg
import numpy as np
import pybullet as pybullet
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = (
    PROJECT_ROOT
    / "scripts"
    / "panda_7dof"
    / "generate_uniform_dataset.py"
)
MODULE_NAME = "generate_panda_7dof_uniform_dataset"
MODULE_SPEC = importlib.util.spec_from_file_location(MODULE_NAME, SCRIPT_PATH)
if MODULE_SPEC is None or MODULE_SPEC.loader is None:
    raise RuntimeError(f"failed to load Panda dataset script: {SCRIPT_PATH}")
DATASET_MODULE = importlib.util.module_from_spec(MODULE_SPEC)
sys.modules[MODULE_NAME] = DATASET_MODULE
MODULE_SPEC.loader.exec_module(DATASET_MODULE)

PandaUniformDatasetSettings = DATASET_MODULE.PandaUniformDatasetSettings
run_panda_uniform_dataset_generation = (
    DATASET_MODULE.run_panda_uniform_dataset_generation
)


@pytest.fixture()
def small_dataset_run(tmp_path: Path) -> tuple[object, Path]:
    """작은 DIRECT 데이터 생성 결과를 여러 테스트가 공유한다."""
    output_directory = tmp_path / "stage9_3"
    result = run_panda_uniform_dataset_generation(
        settings=PandaUniformDatasetSettings(
            number_of_samples=8,
            random_seed=7,
            near_boundary_distance=0.1,
        ),
        output_directory=output_directory,
    )

    return result, output_directory


def test_default_near_boundary_distance_matches_paper_range() -> None:
    """기본 near 영역은 거리 절댓값 0.1 m 이하이다."""
    settings = PandaUniformDatasetSettings(number_of_samples=1)

    assert settings.near_boundary_distance == pytest.approx(0.1)


@pytest.mark.parametrize(
    ("keyword_arguments", "error_type", "message"),
    [
        ({"number_of_samples": 0}, ValueError, "must be positive"),
        ({"number_of_samples": True}, TypeError, "must be an integer"),
        (
            {"number_of_samples": 1, "random_seed": False},
            TypeError,
            "random_seed must be an integer",
        ),
        (
            {"number_of_samples": 1, "near_boundary_distance": 0.0},
            ValueError,
            "near_boundary_distance must be a positive finite value",
        ),
        (
            {"number_of_samples": 1, "number_of_workers": True},
            TypeError,
            "number_of_workers must be an integer",
        ),
        (
            {"number_of_samples": 1, "number_of_workers": 0},
            ValueError,
            "number_of_workers must be positive",
        ),
    ],
)
def test_invalid_settings_are_rejected_before_execution(
    keyword_arguments: dict[str, object],
    error_type: type[Exception],
    message: str,
) -> None:
    """잘못된 표본·seed·거리 설정을 장면 연결 전에 거부한다."""
    with pytest.raises(error_type, match=message):
        PandaUniformDatasetSettings(**keyword_arguments)


def test_run_saves_expected_files_and_array_contracts(
    small_dataset_run: tuple[object, Path],
) -> None:
    """데이터, JSON과 histogram을 정해진 이름과 형태로 저장한다."""
    result, output_directory = small_dataset_run

    assert {path.name for path in output_directory.iterdir()} == {
        "uniform_dataset.npz",
        "dataset_summary.json",
        "distance_histogram.png",
    }
    with np.load(result.dataset_path) as dataset:
        assert set(dataset.files) == {
            "joint_angles",
            "distances",
            "nearest_sources",
            "joint_limits",
        }
        assert dataset["joint_angles"].shape == (8, 7)
        assert dataset["distances"].shape == (8, 1)
        assert dataset["nearest_sources"].shape == (8,)
        assert dataset["joint_limits"].shape == (7, 2)
        np.testing.assert_array_equal(
            dataset["joint_angles"],
            result.joint_angles,
        )
        np.testing.assert_array_equal(
            dataset["distances"],
            result.distances,
        )


def test_summary_matches_saved_distance_and_source_arrays(
    small_dataset_run: tuple[object, Path],
) -> None:
    """JSON 통계가 저장 배열에서 다시 계산된다."""
    result, _ = small_dataset_run
    with result.summary_path.open(encoding="utf-8") as summary_file:
        summary = json.load(summary_file)

    distance_vector = result.distances[:, 0]
    collision_mask = distance_vector <= 0.0
    near_mask = np.abs(distance_vector) <= 0.1
    environment_mask = result.nearest_sources == "environment"
    self_mask = result.nearest_sources == "self"

    expected_urdf_path = DATASET_MODULE.DEFAULT_PANDA_URDF_PATH.resolve()
    with expected_urdf_path.open("rb") as urdf_file:
        expected_sha256 = hashlib.file_digest(
            urdf_file,
            "sha256",
        ).hexdigest()

    assert summary["robot_model"] == {
        "urdf_path": str(expected_urdf_path),
        "urdf_sha256": expected_sha256,
    }
    assert summary["settings"]["number_of_samples"] == 8
    assert summary["settings"]["random_seed"] == 7
    assert summary["execution"]["mode"] == "serial"
    assert summary["execution"]["number_of_workers"] == 1
    assert summary["execution"]["multiprocessing_start_method"] is None
    assert summary["execution"]["elapsed_seconds"] > 0.0
    assert summary["execution"]["samples_per_second"] > 0.0
    assert summary["shapes"]["joint_angles"] == [8, 7]
    assert summary["collision"]["count"] == int(np.sum(collision_mask))
    assert summary["collision"]["ratio"] == pytest.approx(
        np.mean(collision_mask)
    )
    assert summary["near_boundary"]["count"] == int(np.sum(near_mask))
    assert summary["nearest_source_counts"] == {
        "environment": int(np.sum(environment_mask)),
        "self": int(np.sum(self_mask)),
    }
    assert summary["collision_source_counts"] == {
        "environment": int(np.sum(collision_mask & environment_mask)),
        "self": int(np.sum(collision_mask & self_mask)),
    }


def test_histogram_is_a_nonempty_rendered_image(
    small_dataset_run: tuple[object, Path],
) -> None:
    """저장된 histogram을 실제 이미지 배열로 다시 읽을 수 있다."""
    result, _ = small_dataset_run

    assert result.histogram_path.stat().st_size > 0
    rendered_image = mpimg.imread(result.histogram_path)
    assert rendered_image.ndim == 3
    assert rendered_image.shape[0] > 100
    assert rendered_image.shape[1] > 100


def test_existing_outputs_are_not_overwritten_or_connected_by_default(
    small_dataset_run: tuple[object, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """기존 결과가 있으면 PyBullet 연결 전 즉시 중단한다."""
    _, output_directory = small_dataset_run

    def fail_if_connected(*, gui: bool) -> int:
        raise AssertionError(f"unexpected PyBullet connection: gui={gui}")

    monkeypatch.setattr(DATASET_MODULE, "connect_pybullet", fail_if_connected)
    with pytest.raises(FileExistsError, match="without --overwrite"):
        run_panda_uniform_dataset_generation(
            settings=PandaUniformDatasetSettings(number_of_samples=2),
            output_directory=output_directory,
        )


def test_missing_urdf_is_rejected_before_pybullet_connection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """존재하지 않는 모델은 PyBullet 연결 전에 즉시 거부한다."""

    def fail_if_connected(*, gui: bool) -> int:
        raise AssertionError(f"unexpected PyBullet connection: gui={gui}")

    monkeypatch.setattr(DATASET_MODULE, "connect_pybullet", fail_if_connected)
    with pytest.raises(FileNotFoundError, match="Panda URDF does not exist"):
        run_panda_uniform_dataset_generation(
            settings=PandaUniformDatasetSettings(number_of_samples=2),
            output_directory=tmp_path / "missing_model",
            urdf_path=tmp_path / "missing.urdf",
        )


def test_pybullet_disconnects_when_generation_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GT labeling 예외가 발생해도 생성용 DIRECT client를 종료한다."""
    connected_client_ids: list[int] = []
    real_connect = DATASET_MODULE.connect_pybullet

    def recording_connect(*, gui: bool) -> int:
        physics_client_id = real_connect(gui=gui)
        connected_client_ids.append(physics_client_id)
        return physics_client_id

    def fail_generation(*args: object, **kwargs: object) -> object:
        raise RuntimeError("synthetic labeling failure")

    monkeypatch.setattr(DATASET_MODULE, "connect_pybullet", recording_connect)
    monkeypatch.setattr(
        DATASET_MODULE,
        "generate_uniform_panda_7dof_dataset",
        fail_generation,
    )

    with pytest.raises(RuntimeError, match="synthetic labeling failure"):
        run_panda_uniform_dataset_generation(
            settings=PandaUniformDatasetSettings(number_of_samples=2),
            output_directory=tmp_path / "failed_run",
        )

    assert len(connected_client_ids) == 1
    assert not pybullet.isConnected(connected_client_ids[0])
