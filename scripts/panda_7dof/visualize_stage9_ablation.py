"""Panda Stage 9의 2x2 ablation을 논문용 figure와 표로 정리한다."""

import argparse
import csv
import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SUMMARY_PATHS = {
    "joint_none": (
        PROJECT_ROOT
        / "outputs"
        / "stage9_5_panda_joint_nn_none_test"
        / "evaluation_summary.json"
    ),
    "joint_active": (
        PROJECT_ROOT
        / "outputs"
        / "stage9_7_panda_joint_nn_active_test"
        / "evaluation_summary.json"
    ),
    "se3_none": (
        PROJECT_ROOT
        / "outputs"
        / "stage9_9_panda_se3_nn_none_test"
        / "evaluation_summary.json"
    ),
    "se3_active": (
        PROJECT_ROOT
        / "outputs"
        / "stage9_11_panda_se3_nn_active_test"
        / "evaluation_summary.json"
    ),
}
DEFAULT_OUTPUT_DIRECTORY = (
    PROJECT_ROOT / "outputs" / "stage9_12_panda_ablation"
)
CONDITION_KEYS = (
    "joint_none",
    "joint_active",
    "se3_none",
    "se3_active",
)
FIGURE_PNG_NAME = "panda_ablation_tradeoff.png"
FIGURE_PDF_NAME = "panda_ablation_tradeoff.pdf"
SUMMARY_NAME = "ablation_summary.json"
CSV_NAME = "ablation_metrics.csv"
LATEX_TABLE_NAME = "panda_ablation_table.tex"
OUTPUT_NAMES = (
    FIGURE_PNG_NAME,
    FIGURE_PDF_NAME,
    SUMMARY_NAME,
    CSV_NAME,
    LATEX_TABLE_NAME,
)
REPRESENTATION_COLORS = {
    "JointNN": "#4D4D4D",
    "SE3NN": "#0072B2",
}
REPRESENTATION_MARKERS = {
    "JointNN": "o",
    "SE3NN": "s",
}


@dataclass(frozen=True)
class ConditionMetrics:
    """한 representation/sampling 조건의 고정 test 결과."""

    key: str
    model_name: str
    procedure: str
    mse: float
    near_mse: float
    accuracy: float
    near_accuracy: float
    auroc: float
    near_auroc: float
    checkpoint_sha256: str
    prediction_sha256: str
    summary_path: str


@dataclass(frozen=True)
class PandaAblationResults:
    """공통 test 계약과 네 ablation 조건의 검증된 결과."""

    conditions: tuple[ConditionMetrics, ...]
    test_dataset_sha256: str
    sample_count: int
    near_sample_count: int
    collision_sample_count: int
    near_collision_sample_count: int
    near_boundary_distance: float


@dataclass(frozen=True)
class PandaAblationArtifacts:
    """저장된 논문용 figure와 데이터 표 경로."""

    figure_png_path: Path
    figure_pdf_path: Path
    summary_path: Path
    csv_path: Path
    latex_table_path: Path


def _sha256_file(path: Path) -> str:
    """결과 artifact의 SHA-256을 계산한다."""
    with path.open("rb") as input_file:
        return hashlib.file_digest(input_file, "sha256").hexdigest()


def _finite_float(value: object, *, name: str) -> float:
    """JSON 수치가 유한한 float인지 확인한다."""
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be numeric") from error
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _positive_integer(value: object, *, name: str) -> int:
    """JSON 표본 수가 양의 정수인지 확인한다."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def _mapping(value: object, *, name: str) -> Mapping[str, Any]:
    """중첩 JSON 값이 mapping인지 확인한다."""
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    return value


def _read_summary(path: Path) -> Mapping[str, Any]:
    """평가 summary JSON을 읽고 최상위 형태를 검증한다."""
    if not path.is_file():
        raise FileNotFoundError(f"evaluation summary does not exist: {path}")
    with path.open(encoding="utf-8") as summary_file:
        value = json.load(summary_file)
    return _mapping(value, name="evaluation summary")


def _parse_condition(
    key: str,
    summary_path: Path,
) -> tuple[ConditionMetrics, dict[str, object]]:
    """한 평가 JSON에서 metric과 공통 test 계약을 추출한다."""
    summary = _read_summary(summary_path)
    regression = _mapping(
        summary.get("regression_metrics"),
        name="regression_metrics",
    )
    classification = _mapping(
        summary.get("classification_metrics"),
        name="classification_metrics",
    )
    model = _mapping(summary.get("model"), name="model")
    checkpoint = _mapping(summary.get("checkpoint"), name="checkpoint")
    predictions = _mapping(summary.get("predictions"), name="predictions")
    test_dataset = _mapping(
        summary.get("test_dataset"),
        name="test_dataset",
    )
    settings = _mapping(summary.get("settings"), name="settings")

    expected_model = "JointNN" if key.startswith("joint_") else "SE3NN"
    model_name = model.get("name")
    if model_name != expected_model:
        raise ValueError(
            f"{key} must contain model name {expected_model}, got {model_name}"
        )
    procedure = "active" if key.endswith("_active") else "none"

    checkpoint_sha256 = checkpoint.get("sha256")
    prediction_sha256 = predictions.get("sha256")
    test_sha256 = test_dataset.get("sha256")
    for name, value in (
        ("checkpoint sha256", checkpoint_sha256),
        ("prediction sha256", prediction_sha256),
        ("test dataset sha256", test_sha256),
    ):
        if not isinstance(value, str) or len(value) != 64:
            raise ValueError(f"{name} must be a 64-character string")

    sample_count = _positive_integer(
        test_dataset.get("sample_count"),
        name="test sample_count",
    )
    near_sample_count = _positive_integer(
        regression.get("near_sample_count"),
        name="near_sample_count",
    )
    collision_sample_count = _positive_integer(
        classification.get("collision_sample_count"),
        name="collision_sample_count",
    )
    near_collision_sample_count = _positive_integer(
        classification.get("near_collision_sample_count"),
        name="near_collision_sample_count",
    )
    prediction_shape = predictions.get("shape")
    if prediction_shape != [sample_count, 1]:
        raise ValueError("prediction shape must match test sample count")

    metrics = ConditionMetrics(
        key=key,
        model_name=expected_model,
        procedure=procedure,
        mse=_finite_float(regression.get("mse"), name="mse"),
        near_mse=_finite_float(
            regression.get("near_mse"),
            name="near_mse",
        ),
        accuracy=_finite_float(
            classification.get("accuracy"),
            name="accuracy",
        ),
        near_accuracy=_finite_float(
            classification.get("near_accuracy"),
            name="near_accuracy",
        ),
        auroc=_finite_float(classification.get("auroc"), name="auroc"),
        near_auroc=_finite_float(
            classification.get("near_auroc"),
            name="near_auroc",
        ),
        checkpoint_sha256=checkpoint_sha256,
        prediction_sha256=prediction_sha256,
        summary_path=str(summary_path),
    )
    common_contract = {
        "test_dataset_sha256": test_sha256,
        "sample_count": sample_count,
        "near_sample_count": near_sample_count,
        "collision_sample_count": collision_sample_count,
        "near_collision_sample_count": near_collision_sample_count,
        "near_boundary_distance": _finite_float(
            settings.get("near_boundary_distance"),
            name="near_boundary_distance",
        ),
    }
    return metrics, common_contract


def load_panda_ablation_results(
    summary_paths: Mapping[str, str | Path] = DEFAULT_SUMMARY_PATHS,
) -> PandaAblationResults:
    """네 평가 JSON이 같은 test 계약인지 확인해 한 결과로 묶는다."""
    if set(summary_paths) != set(CONDITION_KEYS):
        raise ValueError(
            "summary_paths must contain joint_none, joint_active, "
            "se3_none, and se3_active"
        )

    conditions: list[ConditionMetrics] = []
    contracts: list[dict[str, object]] = []
    for key in CONDITION_KEYS:
        resolved_path = Path(summary_paths[key]).expanduser().resolve()
        condition, contract = _parse_condition(key, resolved_path)
        conditions.append(condition)
        contracts.append(contract)

    reference_contract = contracts[0]
    for contract in contracts[1:]:
        if contract != reference_contract:
            raise ValueError(
                "all ablation conditions must use the same fixed test contract"
            )

    return PandaAblationResults(
        conditions=tuple(conditions),
        test_dataset_sha256=str(
            reference_contract["test_dataset_sha256"]
        ),
        sample_count=int(reference_contract["sample_count"]),
        near_sample_count=int(reference_contract["near_sample_count"]),
        collision_sample_count=int(
            reference_contract["collision_sample_count"]
        ),
        near_collision_sample_count=int(
            reference_contract["near_collision_sample_count"]
        ),
        near_boundary_distance=float(
            reference_contract["near_boundary_distance"]
        ),
    )


def _condition_map(
    results: PandaAblationResults,
) -> dict[str, ConditionMetrics]:
    """조건 key로 metric을 찾는 mapping을 만든다."""
    return {condition.key: condition for condition in results.conditions}


def _effect(
    baseline: ConditionMetrics,
    comparison: ConditionMetrics,
) -> dict[str, float]:
    """baseline에서 comparison으로 바뀐 핵심 효과량을 계산한다."""
    return {
        "mse_reduction_percent": (
            (baseline.mse - comparison.mse) / baseline.mse * 100.0
        ),
        "near_mse_reduction_percent": (
            (baseline.near_mse - comparison.near_mse)
            / baseline.near_mse
            * 100.0
        ),
        "accuracy_delta_percentage_points": (
            (comparison.accuracy - baseline.accuracy) * 100.0
        ),
        "near_accuracy_delta_percentage_points": (
            (comparison.near_accuracy - baseline.near_accuracy) * 100.0
        ),
        "auroc_delta": comparison.auroc - baseline.auroc,
        "near_auroc_delta": comparison.near_auroc - baseline.near_auroc,
    }


def build_ablation_summary(results: PandaAblationResults) -> dict[str, object]:
    """논문 표와 해석이 공유할 machine-readable summary를 만든다."""
    conditions = _condition_map(results)
    return {
        "protocol": {
            "single_seed": True,
            "test_dataset_sha256": results.test_dataset_sha256,
            "sample_count": results.sample_count,
            "near_sample_count": results.near_sample_count,
            "collision_sample_count": results.collision_sample_count,
            "near_collision_sample_count": results.near_collision_sample_count,
            "near_boundary_distance_m": results.near_boundary_distance,
        },
        "conditions": {
            condition.key: asdict(condition)
            for condition in results.conditions
        },
        "effects": {
            "joint_active_vs_none": _effect(
                conditions["joint_none"],
                conditions["joint_active"],
            ),
            "se3_active_vs_none": _effect(
                conditions["se3_none"],
                conditions["se3_active"],
            ),
            "se3_none_vs_joint_none": _effect(
                conditions["joint_none"],
                conditions["se3_none"],
            ),
            "se3_active_vs_joint_active": _effect(
                conditions["joint_active"],
                conditions["se3_active"],
            ),
        },
    }


def _plot_panel(
    axes: Axes,
    results: PandaAblationResults,
    *,
    mse_field: str,
    accuracy_field: str,
    title: str,
) -> None:
    """MSE-정확도 평면에 none에서 active로의 이동을 직접 표시한다."""
    condition_by_key = _condition_map(results)
    all_x_values = [
        float(getattr(condition, mse_field)) * 1e5
        for condition in results.conditions
    ]
    all_y_values = [
        float(getattr(condition, accuracy_field)) * 100.0
        for condition in results.conditions
    ]
    x_padding = max(np.ptp(all_x_values) * 0.17, 0.35)
    y_padding = max(np.ptp(all_y_values) * 0.22, 0.18)
    axes.set_xlim(
        min(all_x_values) - x_padding,
        max(all_x_values) + x_padding,
    )
    axes.set_ylim(
        min(all_y_values) - y_padding,
        max(all_y_values) + y_padding,
    )

    label_offsets = {
        "joint_none": (-8, -13),
        "joint_active": (-8, 5),
        "se3_none": (8, -13),
        "se3_active": (8, 5),
    }
    for model_key, model_name in (("joint", "JointNN"), ("se3", "SE3NN")):
        none_condition = condition_by_key[f"{model_key}_none"]
        active_condition = condition_by_key[f"{model_key}_active"]
        color = REPRESENTATION_COLORS[model_name]
        marker = REPRESENTATION_MARKERS[model_name]
        none_point = (
            float(getattr(none_condition, mse_field)) * 1e5,
            float(getattr(none_condition, accuracy_field)) * 100.0,
        )
        active_point = (
            float(getattr(active_condition, mse_field)) * 1e5,
            float(getattr(active_condition, accuracy_field)) * 100.0,
        )
        axes.annotate(
            "",
            xy=active_point,
            xytext=none_point,
            arrowprops={
                "arrowstyle": "-|>",
                "color": color,
                "linewidth": 1.35,
                "mutation_scale": 11,
                "shrinkA": 7,
                "shrinkB": 7,
            },
            zorder=2,
        )
        for condition, point in (
            (none_condition, none_point),
            (active_condition, active_point),
        ):
            is_active = condition.procedure == "active"
            axes.scatter(
                *point,
                s=52,
                marker=marker,
                facecolor=color if is_active else "white",
                edgecolor=color,
                linewidth=1.4,
                zorder=3,
            )
            x_offset, y_offset = label_offsets[condition.key]
            axes.annotate(
                f"{model_name} · {condition.procedure}",
                xy=point,
                xytext=(x_offset, y_offset),
                textcoords="offset points",
                ha="right" if x_offset < 0 else "left",
                va="top" if y_offset < 0 else "bottom",
                color=color,
                fontsize=8.2,
                fontweight="normal",
            )

    axes.set_title(title, loc="left", fontsize=10, fontweight="normal")
    axes.set_xlabel(r"Distance MSE ($\times 10^{-5}$)")
    axes.set_ylabel("Collision accuracy (%)")
    axes.xaxis.set_major_locator(MaxNLocator(nbins=5))
    axes.yaxis.set_major_locator(MaxNLocator(nbins=5))
    axes.grid(True, color="#D7D7D7", linewidth=0.55, alpha=0.75)
    axes.set_axisbelow(True)
    axes.spines["top"].set_visible(False)
    axes.spines["right"].set_visible(False)


def plot_panda_ablation_tradeoff(
    results: PandaAblationResults,
) -> tuple[Figure, np.ndarray[Any, np.dtype[np.object_]]]:
    """전체 및 경계 test의 정확도-거리오차 trade-off를 한 figure로 그린다."""
    with plt.rc_context(
        {
            "font.family": "DejaVu Serif",
            "font.size": 8.5,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    ):
        figure, axes = plt.subplots(1, 2, figsize=(7.15, 3.25))
        _plot_panel(
            axes[0],
            results,
            mse_field="mse",
            accuracy_field="accuracy",
            title="(a) All test configurations",
        )
        _plot_panel(
            axes[1],
            results,
            mse_field="near_mse",
            accuracy_field="near_accuracy",
            title=(
                "(b) Near boundary "
                rf"($|d|\leq {results.near_boundary_distance:.1f}$ m)"
            ),
        )
        figure.suptitle(
            "Panda 7-DoF collision-distance ablation",
            fontsize=11,
            fontweight="normal",
            y=0.98,
        )
        figure.text(
            0.5,
            0.025,
            (
                "Arrows show none → active; open markers: none, filled "
                f"markers: active. Single seed, n = {results.sample_count:,}."
            ),
            ha="center",
            va="bottom",
            fontsize=7.5,
            color="#4D4D4D",
        )
        figure.subplots_adjust(
            left=0.09,
            right=0.985,
            bottom=0.22,
            top=0.82,
            wspace=0.30,
        )
    return figure, axes


def _format_latex_mse(value: float, *, bold: bool) -> str:
    """MSE를 논문 표의 scientific notation으로 변환한다."""
    exponent = int(math.floor(math.log10(abs(value))))
    mantissa = value / (10.0**exponent)
    expression = rf"{mantissa:.4f}\times 10^{{{exponent}}}"
    if bold:
        expression = rf"\mathbf{{{expression}}}"
    return f"${expression}$"


def _format_latex_decimal(value: float, *, bold: bool) -> str:
    """정확도·AUROC를 논문 표의 소수 표기로 변환한다."""
    expression = f"{value:.6f}"
    if bold:
        expression = rf"\mathbf{{{expression}}}"
    return f"${expression}$"


def _latex_table(results: PandaAblationResults) -> str:
    """여섯 지표와 단일-seed 조건을 명시한 booktabs 표를 만든다."""
    metrics = results.conditions
    best_mse = min(condition.mse for condition in metrics)
    best_near_mse = min(condition.near_mse for condition in metrics)
    best_accuracy = max(condition.accuracy for condition in metrics)
    best_near_accuracy = max(
        condition.near_accuracy for condition in metrics
    )
    best_auroc = max(condition.auroc for condition in metrics)
    best_near_auroc = max(condition.near_auroc for condition in metrics)
    rows = []
    for condition in metrics:
        rows.append(
            " & ".join(
                (
                    condition.model_name,
                    condition.procedure,
                    _format_latex_mse(
                        condition.mse,
                        bold=condition.mse == best_mse,
                    ),
                    _format_latex_mse(
                        condition.near_mse,
                        bold=condition.near_mse == best_near_mse,
                    ),
                    _format_latex_decimal(
                        condition.accuracy,
                        bold=condition.accuracy == best_accuracy,
                    ),
                    _format_latex_decimal(
                        condition.near_accuracy,
                        bold=condition.near_accuracy == best_near_accuracy,
                    ),
                    _format_latex_decimal(
                        condition.auroc,
                        bold=condition.auroc == best_auroc,
                    ),
                    _format_latex_decimal(
                        condition.near_auroc,
                        bold=condition.near_auroc == best_near_auroc,
                    ),
                )
            )
            + r" \\"
        )
    return "\n".join(
        (
            r"\begin{table}[t]",
            r"\centering",
            r"\caption{Panda 7-DoF single-seed ablation on the same fixed "
            r"test set. Lower MSE and higher classification metrics are "
            r"better; best values are bold.}",
            r"\label{tab:panda-ablation}",
            r"\small",
            r"\setlength{\tabcolsep}{3.5pt}",
            r"\begin{tabular}{llrrrrrr}",
            r"\toprule",
            r"Model & Sampling & MSE $\downarrow$ & near-MSE $\downarrow$ & "
            r"Acc. $\uparrow$ & near-Acc. $\uparrow$ & AUROC $\uparrow$ & "
            r"near-AUROC $\uparrow$ \\",
            r"\midrule",
            *rows,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
            "",
        )
    )


def _check_output_paths(
    output_directory: str | Path,
    *,
    overwrite: bool,
) -> tuple[Path, dict[str, Path]]:
    """모든 출력 경로를 확정하고 비의도적 덮어쓰기를 막는다."""
    if not isinstance(overwrite, bool):
        raise TypeError("overwrite must be a bool")
    resolved_output = Path(output_directory).expanduser().resolve()
    output_paths = {
        name: resolved_output / name
        for name in OUTPUT_NAMES
    }
    existing = [path.name for path in output_paths.values() if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "refusing to overwrite existing ablation outputs without "
            f"--overwrite: {', '.join(existing)}"
        )
    return resolved_output, output_paths


def save_panda_ablation_artifacts(
    *,
    summary_paths: Mapping[str, str | Path] = DEFAULT_SUMMARY_PATHS,
    output_directory: str | Path = DEFAULT_OUTPUT_DIRECTORY,
    overwrite: bool = False,
) -> PandaAblationArtifacts:
    """검증된 네 JSON에서 figure, CSV, JSON 및 LaTeX 표를 저장한다."""
    resolved_output, paths = _check_output_paths(
        output_directory,
        overwrite=overwrite,
    )
    results = load_panda_ablation_results(summary_paths)
    summary = build_ablation_summary(results)
    resolved_output.mkdir(parents=True, exist_ok=True)

    figure, _ = plot_panda_ablation_tradeoff(results)
    figure.savefig(
        paths[FIGURE_PNG_NAME],
        dpi=300,
        facecolor="white",
    )
    figure.savefig(
        paths[FIGURE_PDF_NAME],
        facecolor="white",
        metadata={
            "Title": "Panda 7-DoF collision-distance ablation",
            "Subject": "JointNN/SE3NN and none/active comparison",
        },
    )
    plt.close(figure)

    with paths[SUMMARY_NAME].open("w", encoding="utf-8") as summary_file:
        json.dump(summary, summary_file, indent=2, sort_keys=True)
        summary_file.write("\n")

    fieldnames = (
        "condition",
        "model",
        "sampling",
        "mse",
        "near_mse",
        "accuracy",
        "near_accuracy",
        "auroc",
        "near_auroc",
    )
    with paths[CSV_NAME].open(
        "w",
        encoding="utf-8",
        newline="",
    ) as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for condition in results.conditions:
            writer.writerow(
                {
                    "condition": condition.key,
                    "model": condition.model_name,
                    "sampling": condition.procedure,
                    "mse": f"{condition.mse:.12g}",
                    "near_mse": f"{condition.near_mse:.12g}",
                    "accuracy": f"{condition.accuracy:.12g}",
                    "near_accuracy": f"{condition.near_accuracy:.12g}",
                    "auroc": f"{condition.auroc:.12g}",
                    "near_auroc": f"{condition.near_auroc:.12g}",
                }
            )

    paths[LATEX_TABLE_NAME].write_text(
        _latex_table(results),
        encoding="utf-8",
    )
    artifact_hashes = {
        name: _sha256_file(path)
        for name, path in paths.items()
        if name != SUMMARY_NAME
    }
    summary["artifacts"] = {
        name: {
            "path": str(path),
            "sha256": artifact_hashes[name],
        }
        for name, path in paths.items()
        if name != SUMMARY_NAME
    }
    with paths[SUMMARY_NAME].open("w", encoding="utf-8") as summary_file:
        json.dump(summary, summary_file, indent=2, sort_keys=True)
        summary_file.write("\n")

    return PandaAblationArtifacts(
        figure_png_path=paths[FIGURE_PNG_NAME],
        figure_pdf_path=paths[FIGURE_PDF_NAME],
        summary_path=paths[SUMMARY_NAME],
        csv_path=paths[CSV_NAME],
        latex_table_path=paths[LATEX_TABLE_NAME],
    )


def _build_argument_parser() -> argparse.ArgumentParser:
    """Stage 9 ablation artifact 생성 CLI를 정의한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIRECTORY,
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    """기본 네 평가 JSON에서 논문용 결과를 생성한다."""
    arguments = _build_argument_parser().parse_args()
    artifacts = save_panda_ablation_artifacts(
        output_directory=arguments.output_dir,
        overwrite=arguments.overwrite,
    )
    print(f"figure PNG: {artifacts.figure_png_path}")
    print(f"figure PDF: {artifacts.figure_pdf_path}")
    print(f"summary JSON: {artifacts.summary_path}")
    print(f"metrics CSV: {artifacts.csv_path}")
    print(f"LaTeX table: {artifacts.latex_table_path}")


if __name__ == "__main__":
    main()
