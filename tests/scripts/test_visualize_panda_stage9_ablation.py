"""Panda Stage 9 논문용 ablation 시각화 테스트."""

import csv
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = (
    PROJECT_ROOT
    / "scripts"
    / "panda_7dof"
    / "visualize_stage9_ablation.py"
)
MODULE_NAME = "visualize_panda_stage9_ablation"
MODULE_SPEC = importlib.util.spec_from_file_location(MODULE_NAME, SCRIPT_PATH)
if MODULE_SPEC is None or MODULE_SPEC.loader is None:
    raise RuntimeError(f"failed to load Stage 9 visualization: {SCRIPT_PATH}")
VISUALIZATION_MODULE = importlib.util.module_from_spec(MODULE_SPEC)
sys.modules[MODULE_NAME] = VISUALIZATION_MODULE
MODULE_SPEC.loader.exec_module(VISUALIZATION_MODULE)

load_panda_ablation_results = (
    VISUALIZATION_MODULE.load_panda_ablation_results
)
plot_panda_ablation_tradeoff = (
    VISUALIZATION_MODULE.plot_panda_ablation_tradeoff
)
save_panda_ablation_artifacts = (
    VISUALIZATION_MODULE.save_panda_ablation_artifacts
)


VALUES = {
    "joint_none": (9.14e-5, 8.53e-5, 0.9667, 0.9663, 0.9938, 0.9935),
    "joint_active": (9.88e-5, 9.04e-5, 0.9703, 0.9700, 0.9942, 0.9940),
    "se3_none": (5.06e-5, 4.82e-5, 0.9758, 0.9755, 0.9969, 0.9967),
    "se3_active": (6.43e-5, 6.01e-5, 0.9786, 0.9783, 0.9971, 0.9970),
}


def _write_evaluation_summaries(
    directory: Path,
    *,
    test_hashes: dict[str, str] | None = None,
) -> dict[str, Path]:
    """공통 test 계약을 가진 네 개의 작은 평가 JSON을 만든다."""
    paths = {}
    for index, (condition, metrics) in enumerate(VALUES.items()):
        model_name = "JointNN" if condition.startswith("joint_") else "SE3NN"
        test_hash = (
            test_hashes[condition]
            if test_hashes is not None
            else "a" * 64
        )
        payload = {
            "checkpoint": {
                "path": f"/tmp/{condition}.pt",
                "sha256": f"{index + 1:x}" * 64,
            },
            "regression_metrics": {
                "mse": metrics[0],
                "near_mse": metrics[1],
                "sample_count": 1_000,
                "near_sample_count": 900,
            },
            "classification_metrics": {
                "accuracy": metrics[2],
                "near_accuracy": metrics[3],
                "auroc": metrics[4],
                "near_auroc": metrics[5],
                "sample_count": 1_000,
                "near_sample_count": 900,
                "collision_sample_count": 320,
                "near_collision_sample_count": 300,
            },
            "model": {"name": model_name},
            "predictions": {
                "path": f"/tmp/{condition}.npz",
                "sha256": f"{index + 5:x}" * 64,
                "shape": [1_000, 1],
                "dtype": "float32",
            },
            "settings": {"near_boundary_distance": 0.1},
            "test_dataset": {
                "path": "/tmp/test.npz",
                "sha256": test_hash,
                "sample_count": 1_000,
                "joint_angles_shape": [1_000, 7],
                "distances_shape": [1_000, 1],
            },
        }
        path = directory / f"{condition}.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        paths[condition] = path
    return paths


def test_loads_four_conditions_with_one_fixed_test_contract(
    tmp_path: Path,
) -> None:
    """네 조건의 순서·표본 수·고정 test SHA를 보존한다."""
    results = load_panda_ablation_results(
        _write_evaluation_summaries(tmp_path)
    )

    assert tuple(condition.key for condition in results.conditions) == (
        "joint_none",
        "joint_active",
        "se3_none",
        "se3_active",
    )
    assert results.test_dataset_sha256 == "a" * 64
    assert results.sample_count == 1_000
    assert results.near_sample_count == 900
    assert results.near_boundary_distance == pytest.approx(0.1)


def test_rejects_mixed_test_dataset_hashes(tmp_path: Path) -> None:
    """서로 다른 test NPZ의 metric을 한 ablation으로 섞지 않는다."""
    test_hashes = {condition: "a" * 64 for condition in VALUES}
    test_hashes["se3_active"] = "b" * 64

    with pytest.raises(ValueError, match="same fixed test contract"):
        load_panda_ablation_results(
            _write_evaluation_summaries(
                tmp_path,
                test_hashes=test_hashes,
            )
        )


def test_tradeoff_figure_uses_two_directly_labeled_panels(
    tmp_path: Path,
) -> None:
    """막대 없이 전체·경계 trade-off 두 패널만 만든다."""
    results = load_panda_ablation_results(
        _write_evaluation_summaries(tmp_path)
    )
    figure, axes = plot_panda_ablation_tradeoff(results)
    figure.canvas.draw()

    assert axes.shape == (2,)
    assert axes[0].get_title(loc="left") == "(a) All test configurations"
    assert axes[1].get_title(loc="left").startswith("(b) Near boundary")
    assert all(len(axes_item.containers) == 0 for axes_item in axes)
    assert all(len(axes_item.collections) == 4 for axes_item in axes)
    assert all(
        sum("JointNN" in text.get_text() for text in axes_item.texts) == 2
        for axes_item in axes
    )
    assert all(
        sum("SE3NN" in text.get_text() for text in axes_item.texts) == 2
        for axes_item in axes
    )
    for axes_item in axes:
        label_positions = {
            text.get_text(): text.get_position()
            for text in axes_item.texts
            if "NN" in text.get_text()
        }
        assert label_positions["SE3NN · none"][0] > 0
        assert label_positions["JointNN · active"][0] < 0

    plt.close(figure)


def test_saves_one_figure_in_two_formats_and_paper_table(
    tmp_path: Path,
) -> None:
    """한 figure의 PNG/PDF와 검증 가능한 JSON·CSV·LaTeX 표를 저장한다."""
    summaries_directory = tmp_path / "summaries"
    summaries_directory.mkdir()
    summary_paths = _write_evaluation_summaries(summaries_directory)
    output_directory = tmp_path / "ablation"

    artifacts = save_panda_ablation_artifacts(
        summary_paths=summary_paths,
        output_directory=output_directory,
    )

    assert artifacts.figure_png_path.is_file()
    assert artifacts.figure_pdf_path.read_bytes().startswith(b"%PDF")
    assert plt.imread(artifacts.figure_png_path).size > 0
    with artifacts.csv_path.open(encoding="utf-8", newline="") as csv_file:
        rows = list(csv.DictReader(csv_file))
    assert len(rows) == 4
    assert rows[-1]["condition"] == "se3_active"

    latex = artifacts.latex_table_path.read_text(encoding="utf-8")
    assert "\\begin{table}" in latex
    assert "\\toprule" in latex
    assert "\\mathbf" in latex

    summary = json.loads(artifacts.summary_path.read_text(encoding="utf-8"))
    assert summary["protocol"]["single_seed"] is True
    assert summary["effects"]["se3_active_vs_none"][
        "accuracy_delta_percentage_points"
    ] > 0.0
    for record in summary["artifacts"].values():
        path = Path(record["path"])
        assert hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"]

    with pytest.raises(FileExistsError, match="without --overwrite"):
        save_panda_ablation_artifacts(
            summary_paths=summary_paths,
            output_directory=output_directory,
        )
