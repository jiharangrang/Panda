"""Panda self-collision 쌍 조사 스크립트의 작은 실행 테스트."""

import importlib.util
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = (
    PROJECT_ROOT
    / "scripts"
    / "panda_7dof"
    / "audit_self_collision_pairs.py"
)
MODULE_NAME = "audit_panda_self_collision_pairs"
MODULE_SPEC = importlib.util.spec_from_file_location(MODULE_NAME, SCRIPT_PATH)
if MODULE_SPEC is None or MODULE_SPEC.loader is None:
    raise RuntimeError(f"failed to load Panda audit script: {SCRIPT_PATH}")
AUDIT_MODULE = importlib.util.module_from_spec(MODULE_SPEC)
sys.modules[MODULE_NAME] = AUDIT_MODULE
MODULE_SPEC.loader.exec_module(AUDIT_MODULE)

PandaSelfCollisionAuditSettings = (
    AUDIT_MODULE.PandaSelfCollisionAuditSettings
)
run_panda_self_collision_audit = (
    AUDIT_MODULE.run_panda_self_collision_audit
)


def test_small_audit_saves_all_pair_distances_and_statistics(
    tmp_path: Path,
) -> None:
    """작은 표본에서도 42개 쌍의 원본 거리와 요약을 저장한다."""
    result = run_panda_self_collision_audit(
        settings=PandaSelfCollisionAuditSettings(
            number_of_samples=4,
            random_seed=7,
            progress_interval=0,
        ),
        output_directory=tmp_path / "audit",
    )

    assert result.joint_angles.shape == (4, 7)
    assert result.pair_distances.shape == (4, 42)
    assert len(result.pair_statistics) == 42
    assert result.summary["number_of_pairs"] == 42
    assert result.summary["robot_model"]["urdf_path"] == str(
        AUDIT_MODULE.DEFAULT_PANDA_URDF_PATH.resolve()
    )
    with AUDIT_MODULE.DEFAULT_PANDA_URDF_PATH.open("rb") as urdf_file:
        expected_sha256 = hashlib.file_digest(urdf_file, "sha256").hexdigest()
    assert result.summary["robot_model"]["urdf_sha256"] == expected_sha256
    assert (
        result.summary["pairs_with_observed_collision"]
        + result.summary["pairs_with_zero_observed_collision"]
        == 42
    )
    assert result.audit_path.is_file()
    assert result.summary_path.is_file()
    assert result.pair_statistics_path.is_file()

    with np.load(result.audit_path) as audit:
        assert audit["joint_angles"].shape == (4, 7)
        assert audit["pair_distances"].shape == (4, 42)
        assert audit["first_link_names"].shape == (42,)
        assert audit["second_link_names"].shape == (42,)
        assert audit["joint_limits"].shape == (7, 2)

    with result.summary_path.open(encoding="utf-8") as summary_file:
        saved_summary = json.load(summary_file)
    assert saved_summary["shapes"]["pair_distances"] == [4, 42]
