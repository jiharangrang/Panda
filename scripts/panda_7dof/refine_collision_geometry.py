"""Panda 시각 메시를 정밀한 convex collision compound로 파생 생성한다.

원본 ``assets/``와 ``src/``는 수정하지 않는다. PyBullet V-HACD로 각 시각
메시를 여러 ``o`` 객체로 분해하고, 그 파생 메시만 참조하는 독립 URDF와
수치·시각 검증 자료를 ``outputs/`` 아래에 만든다.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "snu_alcd_matplotlib_cache"),
)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pybullet
from numpy.typing import NDArray

from snu_alcd.collision.panda_self_collision import (
    PandaSelfCollisionPair,
    panda_self_collision_candidate_pairs,
)
from snu_alcd.simulation.panda_model import (
    DEFAULT_PANDA_ARM_CONFIGURATION,
    connect_pybullet,
    get_panda_arm_joint_limits,
    load_panda,
    reset_panda_collision_configuration,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PANDA_ASSET_DIRECTORY = PROJECT_ROOT / "assets" / "robots" / "franka_panda"
SOURCE_URDF_PATH = PANDA_ASSET_DIRECTORY / "panda.urdf"
DEFAULT_OUTPUT_DIRECTORY = (
    PROJECT_ROOT / "outputs" / "stage9_collision_geometry_refinement"
)
DERIVED_URDF_FILENAME = "panda_vhacd.urdf"
FULL_REFINED_URDF_FILENAME = "panda_vhacd_full_refined.urdf"
REPORT_JSON_FILENAME = "collision_geometry_report.json"
REPORT_CSV_FILENAME = "collision_geometry_report.csv"
AUDIT_CSV_FILENAME = "self_collision_comparison.csv"
HAND_POLICY_CSV_FILENAME = "hand_policy_comparison.csv"
LEGACY_HAND_LINK_NAME = "panda_hand"


@dataclass(frozen=True)
class MeshSpecification:
    """한 번 생성하여 하나 이상의 URDF 링크가 공유하는 collision mesh."""

    filename: str
    link_names: tuple[str, ...]
    visual_source: str
    legacy_collision_source: str


@dataclass(frozen=True)
class VhacdSettings:
    """밀착형 collision compound 생성을 위한 V-HACD 설정."""

    resolution: int = 1_000_000
    concavity: float = 5.0e-4
    gamma: float = 1.0e-4
    max_vertices_per_hull: int = 128
    min_volume_per_hull: float = 1.0e-5
    convex_hull_approximation: int = 0


BALANCED_HAND_VHACD_SETTINGS = VhacdSettings(
    resolution=150_000,
    concavity=7.5e-3,
    gamma=7.5e-3,
    max_vertices_per_hull=64,
    min_volume_per_hull=2.0e-4,
    convex_hull_approximation=1,
)
BALANCED_LINK6_VHACD_SETTINGS = VhacdSettings(
    resolution=200_000,
    concavity=5.0e-3,
    gamma=5.0e-3,
    max_vertices_per_hull=64,
    min_volume_per_hull=2.0e-4,
    convex_hull_approximation=1,
)


@dataclass(frozen=True)
class ObjGroup:
    """OBJ의 한 ``o`` 객체와 그 삼각형 face index."""

    name: str
    faces: NDArray[np.int64]


@dataclass(frozen=True)
class ObjMesh:
    """검증에 필요한 OBJ vertex와 객체별 삼각형."""

    vertices: NDArray[np.float64]
    groups: tuple[ObjGroup, ...]


MESH_SPECIFICATIONS = (
    MeshSpecification(
        "link0.obj",
        ("panda_link0",),
        "meshes/collision/link0.obj",
        "meshes/collision/link0.obj",
    ),
    *(
        MeshSpecification(
            f"link{index}.obj",
            (f"panda_link{index}",),
            f"meshes/visual/link{index}.obj",
            f"meshes/collision/link{index}.obj",
        )
        for index in range(1, 7)
    ),
    MeshSpecification(
        "link7.obj",
        ("panda_link7",),
        "meshes/collision/link7.obj",
        "meshes/collision/link7.obj",
    ),
    MeshSpecification(
        "hand.obj",
        ("panda_hand",),
        "meshes/visual/hand.obj",
        "meshes/collision/hand.obj",
    ),
    MeshSpecification(
        "finger.obj",
        ("panda_leftfinger", "panda_rightfinger"),
        "meshes/visual/finger.obj",
        "meshes/collision/finger.obj",
    ),
)


def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate a derived Panda URDF with V-HACD collision compounds "
            "without modifying assets or src."
        )
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=DEFAULT_OUTPUT_DIRECTORY,
    )
    parser.add_argument("--resolution", type=int, default=1_000_000)
    parser.add_argument("--concavity", type=float, default=5.0e-4)
    parser.add_argument("--gamma", type=float, default=1.0e-4)
    parser.add_argument("--max-vertices-per-hull", type=int, default=128)
    parser.add_argument("--min-volume-per-hull", type=float, default=1.0e-5)
    parser.add_argument(
        "--audit-samples",
        type=int,
        default=2_000,
        help="number of uniform configurations for the 42-pair comparison",
    )
    parser.add_argument("--random-seed", type=int, default=0)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace only this script's generated output directory",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="reuse completed V-HACD meshes and continue validation",
    )
    parser.add_argument(
        "--refresh-mesh",
        action="append",
        choices=tuple(spec.filename for spec in MESH_SPECIFICATIONS),
        default=[],
        help="with --resume, regenerate only the named mesh; repeatable",
    )
    return parser.parse_args()


def _validate_settings(settings: VhacdSettings, audit_samples: int) -> None:
    if settings.resolution < 10_000:
        raise ValueError("resolution must be at least 10000")
    if not 0.0 <= settings.concavity <= 1.0:
        raise ValueError("concavity must be within [0, 1]")
    if not 0.0 <= settings.gamma <= 1.0:
        raise ValueError("gamma must be within [0, 1]")
    if settings.max_vertices_per_hull < 4:
        raise ValueError("max_vertices_per_hull must be at least 4")
    if not 0.0 <= settings.min_volume_per_hull <= 0.01:
        raise ValueError("min_volume_per_hull must be within [0, 0.01]")
    if audit_samples <= 0:
        raise ValueError("audit_samples must be positive")


def _prepare_output_directory(
    output_directory: Path,
    *,
    overwrite: bool,
    resume: bool,
) -> Path:
    resolved = output_directory.expanduser().resolve()
    if resolved == PROJECT_ROOT or PROJECT_ROOT not in resolved.parents:
        raise ValueError("output_directory must be a child of the project root")
    if overwrite and resume:
        raise ValueError("--overwrite and --resume are mutually exclusive")
    if resolved.exists():
        if resume:
            return resolved
        if not overwrite:
            raise FileExistsError(
                f"output directory already exists; use --overwrite: {resolved}"
            )
        shutil.rmtree(resolved)
    resolved.mkdir(parents=True)
    return resolved


def _copy_model_assets(model_directory: Path) -> None:
    """파생 URDF가 원본 위치와 무관하게 로드되도록 필요한 파일을 복사한다."""
    shutil.copy2(PANDA_ASSET_DIRECTORY / "LICENSE.txt", model_directory)
    shutil.copytree(
        PANDA_ASSET_DIRECTORY / "meshes" / "visual",
        model_directory / "meshes" / "visual",
    )
    shutil.copytree(
        PANDA_ASSET_DIRECTORY / "meshes" / "collision",
        model_directory / "meshes" / "collision",
    )
    (model_directory / "meshes" / "collision_vhacd").mkdir(parents=True)


def _run_vhacd(
    source_path: Path,
    output_path: Path,
    log_path: Path,
    settings: VhacdSettings,
) -> float:
    """C 확장 stdout을 로그로 격리하고 한 메시를 V-HACD로 분해한다."""
    capture_path = log_path.with_suffix(".stdout.log")
    saved_stdout = os.dup(1)
    saved_stderr = os.dup(2)
    started_at = perf_counter()
    sys.stdout.flush()
    sys.stderr.flush()
    try:
        with capture_path.open("w", encoding="utf-8") as capture_file:
            os.dup2(capture_file.fileno(), 1)
            os.dup2(capture_file.fileno(), 2)
            pybullet.vhacd(
                str(source_path),
                str(output_path),
                str(log_path),
                resolution=settings.resolution,
                concavity=settings.concavity,
                gamma=settings.gamma,
                maxNumVerticesPerCH=settings.max_vertices_per_hull,
                minVolumePerCH=settings.min_volume_per_hull,
                convexhullApproximation=settings.convex_hull_approximation,
            )
    finally:
        os.dup2(saved_stdout, 1)
        os.dup2(saved_stderr, 2)
        os.close(saved_stdout)
        os.close(saved_stderr)
    elapsed = perf_counter() - started_at
    if not output_path.is_file() or output_path.stat().st_size == 0:
        raise RuntimeError(f"V-HACD did not create a mesh: {output_path}")
    normalized_lines = (
        line.rstrip()
        for line in output_path.read_text(
            encoding="utf-8",
            errors="replace",
        ).splitlines()
    )
    output_path.write_text(
        "\n".join(normalized_lines) + "\n",
        encoding="utf-8",
    )
    return elapsed


def _parse_face_vertex(token: str, vertex_count: int) -> int:
    raw_index = int(token.split("/", maxsplit=1)[0])
    index = raw_index - 1 if raw_index > 0 else vertex_count + raw_index
    if not 0 <= index < vertex_count:
        raise ValueError(f"OBJ face vertex index is out of range: {raw_index}")
    return index


def _load_obj(path: Path) -> ObjMesh:
    vertices: list[tuple[float, float, float]] = []
    grouped_faces: list[ObjGroup] = []
    current_name = "default"
    current_faces: list[tuple[int, int, int]] = []

    def finish_group() -> None:
        nonlocal current_faces
        if current_faces:
            grouped_faces.append(
                ObjGroup(
                    name=current_name,
                    faces=np.asarray(current_faces, dtype=np.int64),
                )
            )
            current_faces = []

    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if line.startswith("v "):
            values = line.split()
            vertices.append(tuple(float(value) for value in values[1:4]))
        elif line.startswith("o "):
            finish_group()
            current_name = line[2:].strip() or "unnamed"
        elif line.startswith("f "):
            tokens = line.split()[1:]
            indices = [
                _parse_face_vertex(token, len(vertices)) for token in tokens
            ]
            for offset in range(1, len(indices) - 1):
                current_faces.append(
                    (indices[0], indices[offset], indices[offset + 1])
                )
    finish_group()

    vertex_array = np.asarray(vertices, dtype=np.float64)
    if vertex_array.ndim != 2 or vertex_array.shape[1] != 3:
        raise ValueError(f"OBJ does not contain three-dimensional vertices: {path}")
    if not grouped_faces:
        raise ValueError(f"OBJ does not contain faces: {path}")
    return ObjMesh(vertex_array, tuple(grouped_faces))


def _mesh_statistics(mesh: ObjMesh) -> dict[str, object]:
    face_count = sum(len(group.faces) for group in mesh.groups)
    lower = np.min(mesh.vertices, axis=0)
    upper = np.max(mesh.vertices, axis=0)
    component_volume_sum = 0.0
    for group in mesh.groups:
        triangles = mesh.vertices[group.faces]
        signed_volume = np.einsum(
            "ij,ij->i",
            triangles[:, 0],
            np.cross(triangles[:, 1], triangles[:, 2]),
        ).sum() / 6.0
        component_volume_sum += abs(float(signed_volume))
    return {
        "object_count": len(mesh.groups),
        "vertex_count": len(mesh.vertices),
        "triangle_count": face_count,
        "aabb_lower_m": lower.tolist(),
        "aabb_upper_m": upper.tolist(),
        "aabb_extent_m": (upper - lower).tolist(),
        "component_volume_sum_m3": component_volume_sum,
    }


def _convex_group_planes(
    mesh: ObjMesh,
    group: ObjGroup,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    triangles = mesh.vertices[group.faces]
    normals = np.cross(
        triangles[:, 1] - triangles[:, 0],
        triangles[:, 2] - triangles[:, 0],
    )
    lengths = np.linalg.norm(normals, axis=1)
    valid = lengths > 1.0e-12
    normals = normals[valid] / lengths[valid, None]
    origins = triangles[valid, 0]
    group_vertex_indices = np.unique(group.faces)
    centroid = np.mean(mesh.vertices[group_vertex_indices], axis=0)
    inward = np.einsum("ij,ij->i", normals, centroid - origins) > 0.0
    normals[inward] *= -1.0
    return normals, origins


def _union_plane_violation(
    points: NDArray[np.float64],
    convex_mesh: ObjMesh,
    *,
    chunk_size: int = 512,
) -> NDArray[np.float64]:
    """각 점이 convex compound 밖으로 벗어난 평면 거리의 근사치를 반환한다."""
    planes = [
        _convex_group_planes(convex_mesh, group)
        for group in convex_mesh.groups
    ]
    violations = np.empty(len(points), dtype=np.float64)
    for start in range(0, len(points), chunk_size):
        stop = min(start + chunk_size, len(points))
        chunk = points[start:stop]
        group_violations = []
        for normals, origins in planes:
            signed = np.einsum(
                "pfi,fi->pf",
                chunk[:, None, :] - origins[None, :, :],
                normals,
            )
            group_violations.append(np.max(signed, axis=1))
        violations[start:stop] = np.min(group_violations, axis=0)
    return violations


def _coverage_statistics(
    visual_mesh: ObjMesh,
    collision_mesh: ObjMesh,
) -> dict[str, float]:
    unique_visual_vertices = np.unique(visual_mesh.vertices, axis=0)
    violation = _union_plane_violation(unique_visual_vertices, collision_mesh)
    positive = np.maximum(violation, 0.0)
    return {
        "visual_vertex_count": float(len(unique_visual_vertices)),
        "inside_or_on_ratio": float(np.mean(violation <= 1.0e-9)),
        "within_1mm_ratio": float(np.mean(violation <= 1.0e-3)),
        "within_2mm_ratio": float(np.mean(violation <= 2.0e-3)),
        "outside_plane_violation_mean_m": float(np.mean(positive)),
        "outside_plane_violation_p95_m": float(np.quantile(positive, 0.95)),
        "outside_plane_violation_max_m": float(np.max(positive)),
    }


def _monte_carlo_union_volume(
    mesh: ObjMesh,
    lower: NDArray[np.float64],
    upper: NDArray[np.float64],
    *,
    seed: int,
    sample_count: int = 50_000,
) -> float:
    rng = np.random.default_rng(seed)
    points = rng.uniform(lower, upper, size=(sample_count, 3))
    inside = _union_plane_violation(points, mesh, chunk_size=256) <= 1.0e-9
    return float(np.prod(upper - lower) * np.mean(inside))


def _legacy_hull_settings() -> VhacdSettings:
    return VhacdSettings(
        resolution=100_000,
        concavity=1.0,
        gamma=1.0,
        max_vertices_per_hull=256,
        min_volume_per_hull=0.0,
        convex_hull_approximation=0,
    )


def _settings_for_mesh(
    specification: MeshSpecification,
    default_settings: VhacdSettings,
) -> VhacdSettings:
    """복잡한 hand만 계산비용을 제한하고 나머지는 정밀 설정을 쓴다."""
    if specification.filename == "hand.obj":
        return BALANCED_HAND_VHACD_SETTINGS
    if specification.filename == "link6.obj":
        return BALANCED_LINK6_VHACD_SETTINGS
    return default_settings


def _build_derived_urdf(
    model_directory: Path,
    *,
    output_filename: str,
    use_legacy_hand: bool,
) -> Path:
    tree = ET.parse(SOURCE_URDF_PATH)
    root = tree.getroot()
    expected_links = {
        name for specification in MESH_SPECIFICATIONS for name in specification.link_names
    }
    changed_links: set[str] = set()
    filenames_by_link = {
        link_name: specification.filename
        for specification in MESH_SPECIFICATIONS
        for link_name in specification.link_names
    }
    for link_element in root.findall("link"):
        link_name = link_element.attrib.get("name")
        if link_name not in filenames_by_link:
            continue
        collision_meshes = link_element.findall("./collision/geometry/mesh")
        if len(collision_meshes) != 1:
            raise RuntimeError(
                f"expected exactly one collision mesh for {link_name}"
            )
        if use_legacy_hand and link_name == LEGACY_HAND_LINK_NAME:
            collision_filename = "package://meshes/collision/hand.obj"
        else:
            collision_filename = (
                "package://meshes/collision_vhacd/"
                f"{filenames_by_link[link_name]}"
            )
        collision_meshes[0].set("filename", collision_filename)
        changed_links.add(link_name)
    if changed_links != expected_links:
        missing = ", ".join(sorted(expected_links - changed_links))
        raise RuntimeError(f"derived URDF did not update collision links: {missing}")
    ET.indent(tree, space="  ")
    output_path = model_directory / output_filename
    tree.write(output_path, encoding="utf-8", xml_declaration=True)
    return output_path


def _link_indices_by_name(
    body_id: int,
    physics_client_id: int,
) -> dict[str, int]:
    result = {"panda_link0": -1}
    for joint_index in range(
        pybullet.getNumJoints(body_id, physicsClientId=physics_client_id)
    ):
        info = pybullet.getJointInfo(
            body_id,
            joint_index,
            physicsClientId=physics_client_id,
        )
        result[info[12].decode("utf-8")] = joint_index
    return result


def _link_world_transform(
    body_id: int,
    link_index: int,
    physics_client_id: int,
) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    if link_index == -1:
        return pybullet.getBasePositionAndOrientation(
            body_id,
            physicsClientId=physics_client_id,
        )
    state = pybullet.getLinkState(
        body_id,
        link_index,
        computeForwardKinematics=True,
        physicsClientId=physics_client_id,
    )
    return state[4], state[5]


def _collision_origins_by_link(
    urdf_path: Path,
) -> dict[str, tuple[tuple[float, float, float], tuple[float, float, float, float]]]:
    root = ET.parse(urdf_path).getroot()
    origins = {}
    for link in root.findall("link"):
        collision = link.find("collision")
        if collision is None or collision.find("./geometry/mesh") is None:
            continue
        origin = collision.find("origin")
        xyz = (0.0, 0.0, 0.0)
        rpy = (0.0, 0.0, 0.0)
        if origin is not None:
            xyz = tuple(float(value) for value in origin.get("xyz", "0 0 0").split())
            rpy = tuple(float(value) for value in origin.get("rpy", "0 0 0").split())
        quaternion = pybullet.getQuaternionFromEuler(rpy)
        origins[link.attrib["name"]] = (xyz, quaternion)
    return origins


def _camera_image(
    physics_client_id: int,
    *,
    target: tuple[float, float, float],
    distance: float,
    yaw: float,
    pitch: float,
    width: int = 900,
    height: int = 700,
) -> NDArray[np.uint8]:
    view = pybullet.computeViewMatrixFromYawPitchRoll(
        cameraTargetPosition=target,
        distance=distance,
        yaw=yaw,
        pitch=pitch,
        roll=0.0,
        upAxisIndex=2,
    )
    projection = pybullet.computeProjectionMatrixFOV(
        fov=45.0,
        aspect=width / height,
        nearVal=0.01,
        farVal=max(4.0, distance * 6.0),
    )
    image = pybullet.getCameraImage(
        width,
        height,
        viewMatrix=view,
        projectionMatrix=projection,
        renderer=pybullet.ER_TINY_RENDERER,
        physicsClientId=physics_client_id,
    )[2]
    return np.asarray(image, dtype=np.uint8).reshape(height, width, 4)[..., :3]


def _render_local_mesh(
    mesh_path: Path,
    *,
    color: tuple[float, float, float, float],
    target: tuple[float, float, float],
    distance: float,
) -> NDArray[np.uint8]:
    client = connect_pybullet(gui=False)
    try:
        visual_shape = pybullet.createVisualShape(
            pybullet.GEOM_MESH,
            fileName=str(mesh_path),
            rgbaColor=color,
            physicsClientId=client,
        )
        pybullet.createMultiBody(
            baseMass=0.0,
            baseVisualShapeIndex=visual_shape,
            physicsClientId=client,
        )
        return _camera_image(
            client,
            target=target,
            distance=distance,
            yaw=45.0,
            pitch=-25.0,
        )
    finally:
        pybullet.disconnect(physicsClientId=client)


def _save_link_comparison_figure(
    figure_path: Path,
    specification: MeshSpecification,
    legacy_hull_path: Path,
    active_path: Path,
    *,
    active_title: str = "Active: refined convex compound",
) -> None:
    visual_path = PANDA_ASSET_DIRECTORY / specification.visual_source
    visual_mesh = _load_obj(visual_path)
    lower = np.min(visual_mesh.vertices, axis=0)
    upper = np.max(visual_mesh.vertices, axis=0)
    target_array = (lower + upper) / 2.0
    extent = float(np.max(upper - lower))
    target = tuple(float(value) for value in target_array)
    distance = max(0.25, 2.8 * extent)
    panels = (
        (
            "Visible mesh",
            _render_local_mesh(
                visual_path,
                color=(0.80, 0.82, 0.86, 1.0),
                target=target,
                distance=distance,
            ),
        ),
        (
            "Legacy effective single hull",
            _render_local_mesh(
                legacy_hull_path,
                color=(0.90, 0.05, 0.55, 1.0),
                target=target,
                distance=distance,
            ),
        ),
        (
            active_title,
            _render_local_mesh(
                active_path,
                color=(0.05, 0.72, 0.82, 1.0),
                target=target,
                distance=distance,
            ),
        ),
    )
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.4), constrained_layout=True)
    for axis, (title, image) in zip(axes, panels, strict=True):
        axis.imshow(image)
        axis.set_title(title)
        axis.axis("off")
    figure.suptitle(f"{specification.link_names[0]} collision geometry")
    figure.savefig(figure_path, dpi=150)
    plt.close(figure)


def _add_collision_overlay_bodies(
    body_id: int,
    urdf_path: Path,
    collision_directory: Path,
    legacy_hand_hull_path: Path,
    physics_client_id: int,
) -> None:
    indices = _link_indices_by_name(body_id, physics_client_id)
    origins = _collision_origins_by_link(urdf_path)
    colors = plt.get_cmap("turbo")(
        np.linspace(0.05, 0.95, sum(len(spec.link_names) for spec in MESH_SPECIFICATIONS))
    )
    color_index = 0
    for specification in MESH_SPECIFICATIONS:
        mesh_path = (
            legacy_hand_hull_path
            if LEGACY_HAND_LINK_NAME in specification.link_names
            else collision_directory / specification.filename
        )
        for link_name in specification.link_names:
            link_position, link_orientation = _link_world_transform(
                body_id,
                indices[link_name],
                physics_client_id,
            )
            local_position, local_orientation = origins[link_name]
            world_position, world_orientation = pybullet.multiplyTransforms(
                link_position,
                link_orientation,
                local_position,
                local_orientation,
            )
            color = tuple(float(value) for value in colors[color_index])
            visual_shape = pybullet.createVisualShape(
                pybullet.GEOM_MESH,
                fileName=str(mesh_path),
                rgbaColor=(color[0], color[1], color[2], 0.58),
                physicsClientId=physics_client_id,
            )
            pybullet.createMultiBody(
                baseMass=0.0,
                baseVisualShapeIndex=visual_shape,
                basePosition=world_position,
                baseOrientation=world_orientation,
                physicsClientId=physics_client_id,
            )
            color_index += 1


def _save_robot_overlay(
    figure_path: Path,
    derived_urdf_path: Path,
    collision_directory: Path,
    legacy_hand_hull_path: Path,
    joint_angles: NDArray[np.float64] | tuple[float, ...],
) -> None:
    client = connect_pybullet(gui=False)
    try:
        body_id = load_panda(client, urdf_path=derived_urdf_path)
        reset_panda_collision_configuration(body_id, joint_angles, client)
        for link_index in range(-1, pybullet.getNumJoints(body_id, physicsClientId=client)):
            pybullet.changeVisualShape(
                body_id,
                link_index,
                rgbaColor=(0.82, 0.82, 0.84, 0.24),
                physicsClientId=client,
            )
        _add_collision_overlay_bodies(
            body_id,
            derived_urdf_path,
            collision_directory,
            legacy_hand_hull_path,
            client,
        )
        image = _camera_image(
            client,
            target=(0.0, 0.0, 0.52),
            distance=1.75,
            yaw=45.0,
            pitch=-28.0,
            width=1200,
            height=1000,
        )
        plt.imsave(figure_path, image)
    finally:
        pybullet.disconnect(physicsClientId=client)


def _pair_distance(
    body_id: int,
    pair: PandaSelfCollisionPair,
    physics_client_id: int,
) -> float:
    points = pybullet.getClosestPoints(
        bodyA=body_id,
        bodyB=body_id,
        distance=10.0,
        linkIndexA=pair.first_link_index,
        linkIndexB=pair.second_link_index,
        physicsClientId=physics_client_id,
    )
    if not points:
        raise RuntimeError(
            f"no closest point for {pair.first_link_name} and "
            f"{pair.second_link_name}"
        )
    return min(float(point[8]) for point in points)


def _run_self_collision_comparison(
    derived_urdf_path: Path,
    *,
    sample_count: int,
    random_seed: int,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    client = connect_pybullet(gui=False)
    try:
        legacy_body = load_panda(client)
        refined_body = load_panda(client, urdf_path=derived_urdf_path)
        limits = get_panda_arm_joint_limits(legacy_body, client)
        rng = np.random.default_rng(random_seed)
        configurations = rng.uniform(
            limits[:, 0],
            limits[:, 1],
            size=(sample_count, 7),
        )
        legacy_pairs = panda_self_collision_candidate_pairs(legacy_body, client)
        refined_pairs = panda_self_collision_candidate_pairs(refined_body, client)
        legacy_names = tuple(
            (pair.first_link_name, pair.second_link_name) for pair in legacy_pairs
        )
        refined_names = tuple(
            (pair.first_link_name, pair.second_link_name) for pair in refined_pairs
        )
        if legacy_names != refined_names or len(legacy_pairs) != 42:
            raise RuntimeError("legacy and refined 42-pair contracts differ")
        legacy_distances = np.empty((sample_count, 42), dtype=np.float64)
        refined_distances = np.empty_like(legacy_distances)
        legacy_query_seconds = 0.0
        refined_query_seconds = 0.0
        progress_interval = max(1, sample_count // 10)
        for sample_index, configuration in enumerate(configurations):
            reset_panda_collision_configuration(legacy_body, configuration, client)
            reset_panda_collision_configuration(refined_body, configuration, client)
            query_started_at = perf_counter()
            for pair_index, legacy_pair in enumerate(legacy_pairs):
                legacy_distances[sample_index, pair_index] = _pair_distance(
                    legacy_body,
                    legacy_pair,
                    client,
                )
            legacy_query_seconds += perf_counter() - query_started_at
            query_started_at = perf_counter()
            for pair_index, refined_pair in enumerate(refined_pairs):
                refined_distances[sample_index, pair_index] = _pair_distance(
                    refined_body,
                    refined_pair,
                    client,
                )
            refined_query_seconds += perf_counter() - query_started_at
            if (sample_index + 1) % progress_interval == 0:
                print(
                    "Self-collision comparison: "
                    f"{sample_index + 1}/{sample_count}",
                    flush=True,
                )
        rows = []
        for pair_index, pair_names in enumerate(legacy_names):
            legacy_values = legacy_distances[:, pair_index]
            refined_values = refined_distances[:, pair_index]
            rows.append(
                {
                    "first_link": pair_names[0],
                    "second_link": pair_names[1],
                    "legacy_collision_count": int(np.sum(legacy_values < 0.0)),
                    "refined_collision_count": int(np.sum(refined_values < 0.0)),
                    "legacy_minimum_distance_m": float(np.min(legacy_values)),
                    "refined_minimum_distance_m": float(np.min(refined_values)),
                    "mean_distance_change_m": float(
                        np.mean(refined_values - legacy_values)
                    ),
                    "max_absolute_distance_change_m": float(
                        np.max(np.abs(refined_values - legacy_values))
                    ),
                }
            )
        legacy_minimum = np.min(legacy_distances, axis=1)
        refined_minimum = np.min(refined_distances, axis=1)
        summary = {
            "sample_count": sample_count,
            "random_seed": random_seed,
            "candidate_pair_count": len(legacy_pairs),
            "legacy_colliding_configuration_count": int(
                np.sum(legacy_minimum < 0.0)
            ),
            "refined_colliding_configuration_count": int(
                np.sum(refined_minimum < 0.0)
            ),
            "legacy_minimum_distance_mean_m": float(np.mean(legacy_minimum)),
            "refined_minimum_distance_mean_m": float(np.mean(refined_minimum)),
            "minimum_distance_change_mean_m": float(
                np.mean(refined_minimum - legacy_minimum)
            ),
            "minimum_distance_change_p95_absolute_m": float(
                np.quantile(np.abs(refined_minimum - legacy_minimum), 0.95)
            ),
            "legacy_42_pair_query_seconds": legacy_query_seconds,
            "refined_42_pair_query_seconds": refined_query_seconds,
            "refined_to_legacy_query_time_ratio": (
                refined_query_seconds / legacy_query_seconds
            ),
        }
        return rows, summary
    finally:
        pybullet.disconnect(physicsClientId=client)


def _run_hand_policy_comparison(
    full_refined_urdf_path: Path,
    hybrid_urdf_path: Path,
    *,
    sample_count: int,
    random_seed: int,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """동일 표본에서 hand만 refined/legacy인 두 파생 모델을 비교한다."""
    client = connect_pybullet(gui=False)
    try:
        full_refined_body = load_panda(
            client,
            urdf_path=full_refined_urdf_path,
        )
        hybrid_body = load_panda(client, urdf_path=hybrid_urdf_path)
        limits = get_panda_arm_joint_limits(full_refined_body, client)
        rng = np.random.default_rng(random_seed)
        configurations = rng.uniform(
            limits[:, 0],
            limits[:, 1],
            size=(sample_count, 7),
        )
        full_refined_pairs = tuple(
            pair
            for pair in panda_self_collision_candidate_pairs(
                full_refined_body,
                client,
            )
            if LEGACY_HAND_LINK_NAME
            in (pair.first_link_name, pair.second_link_name)
        )
        hybrid_pairs = tuple(
            pair
            for pair in panda_self_collision_candidate_pairs(
                hybrid_body,
                client,
            )
            if LEGACY_HAND_LINK_NAME
            in (pair.first_link_name, pair.second_link_name)
        )
        pair_names = tuple(
            (pair.first_link_name, pair.second_link_name)
            for pair in full_refined_pairs
        )
        hybrid_names = tuple(
            (pair.first_link_name, pair.second_link_name)
            for pair in hybrid_pairs
        )
        if pair_names != hybrid_names or len(pair_names) != 7:
            raise RuntimeError("hand policy comparison requires the same 7 pairs")

        full_distances = np.empty((sample_count, 7), dtype=np.float64)
        hybrid_distances = np.empty_like(full_distances)
        full_query_seconds = 0.0
        hybrid_query_seconds = 0.0
        for sample_index, configuration in enumerate(configurations):
            reset_panda_collision_configuration(
                full_refined_body,
                configuration,
                client,
            )
            reset_panda_collision_configuration(
                hybrid_body,
                configuration,
                client,
            )
            query_started_at = perf_counter()
            for pair_index, pair in enumerate(full_refined_pairs):
                full_distances[sample_index, pair_index] = _pair_distance(
                    full_refined_body,
                    pair,
                    client,
                )
            full_query_seconds += perf_counter() - query_started_at
            query_started_at = perf_counter()
            for pair_index, pair in enumerate(hybrid_pairs):
                hybrid_distances[sample_index, pair_index] = _pair_distance(
                    hybrid_body,
                    pair,
                    client,
                )
            hybrid_query_seconds += perf_counter() - query_started_at

        rows = []
        for pair_index, names in enumerate(pair_names):
            full_values = full_distances[:, pair_index]
            hybrid_values = hybrid_distances[:, pair_index]
            rows.append(
                {
                    "first_link": names[0],
                    "second_link": names[1],
                    "full_refined_collision_count": int(
                        np.sum(full_values < 0.0)
                    ),
                    "legacy_hand_collision_count": int(
                        np.sum(hybrid_values < 0.0)
                    ),
                    "full_refined_minimum_distance_m": float(
                        np.min(full_values)
                    ),
                    "legacy_hand_minimum_distance_m": float(
                        np.min(hybrid_values)
                    ),
                    "legacy_hand_minus_refined_mean_distance_m": float(
                        np.mean(hybrid_values - full_values)
                    ),
                    "maximum_absolute_distance_change_m": float(
                        np.max(np.abs(hybrid_values - full_values))
                    ),
                }
            )

        full_minimum = np.min(full_distances, axis=1)
        hybrid_minimum = np.min(hybrid_distances, axis=1)
        summary = {
            "sample_count": sample_count,
            "random_seed": random_seed,
            "hand_pair_count": len(pair_names),
            "full_refined_hand_pair_collision_configuration_count": int(
                np.sum(full_minimum < 0.0)
            ),
            "legacy_hand_pair_collision_configuration_count": int(
                np.sum(hybrid_minimum < 0.0)
            ),
            "minimum_distance_change_mean_m": float(
                np.mean(hybrid_minimum - full_minimum)
            ),
            "minimum_distance_change_p95_absolute_m": float(
                np.quantile(np.abs(hybrid_minimum - full_minimum), 0.95)
            ),
            "full_refined_7_pair_query_seconds": full_query_seconds,
            "legacy_hand_7_pair_query_seconds": hybrid_query_seconds,
            "legacy_hand_to_full_refined_query_time_ratio": (
                hybrid_query_seconds / full_query_seconds
            ),
        }
        return rows, summary
    finally:
        pybullet.disconnect(physicsClientId=client)


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError("cannot write an empty CSV")
    with path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    arguments = _parse_arguments()
    settings = VhacdSettings(
        resolution=arguments.resolution,
        concavity=arguments.concavity,
        gamma=arguments.gamma,
        max_vertices_per_hull=arguments.max_vertices_per_hull,
        min_volume_per_hull=arguments.min_volume_per_hull,
    )
    _validate_settings(settings, arguments.audit_samples)
    if arguments.refresh_mesh and not arguments.resume:
        raise ValueError("--refresh-mesh requires --resume")
    output_directory = _prepare_output_directory(
        arguments.output_directory,
        overwrite=arguments.overwrite,
        resume=arguments.resume,
    )
    model_directory = output_directory / "model"
    log_directory = output_directory / "logs"
    legacy_hull_directory = output_directory / "diagnostics" / "legacy_hulls"
    figure_directory = output_directory / "figures"
    model_directory.mkdir(exist_ok=arguments.resume)
    log_directory.mkdir(exist_ok=arguments.resume)
    legacy_hull_directory.mkdir(parents=True, exist_ok=arguments.resume)
    figure_directory.mkdir(exist_ok=arguments.resume)
    if not arguments.resume:
        _copy_model_assets(model_directory)

    collision_directory = model_directory / "meshes" / "collision_vhacd"
    report_rows: list[dict[str, object]] = []
    report_meshes: dict[str, object] = {}
    legacy_settings = _legacy_hull_settings()
    for mesh_index, specification in enumerate(MESH_SPECIFICATIONS):
        print(
            f"[{mesh_index + 1}/{len(MESH_SPECIFICATIONS)}] "
            f"Refining {specification.filename}...",
            flush=True,
        )
        visual_path = PANDA_ASSET_DIRECTORY / specification.visual_source
        legacy_path = PANDA_ASSET_DIRECTORY / specification.legacy_collision_source
        refined_path = collision_directory / specification.filename
        refined_log_path = log_directory / f"{refined_path.stem}.log"
        legacy_hull_path = legacy_hull_directory / specification.filename
        mesh_settings = _settings_for_mesh(specification, settings)
        reuse_mesh = (
            arguments.resume
            and specification.filename not in set(arguments.refresh_mesh)
        )
        if reuse_mesh:
            missing = [
                path
                for path in (refined_path, legacy_hull_path)
                if not path.is_file()
            ]
            if missing:
                missing_text = ", ".join(str(path) for path in missing)
                raise FileNotFoundError(
                    f"cannot resume because generated meshes are missing: {missing_text}"
                )
            elapsed = 0.0
        else:
            elapsed = _run_vhacd(
                visual_path,
                refined_path,
                refined_log_path,
                mesh_settings,
            )
            _run_vhacd(
                legacy_path,
                legacy_hull_path,
                log_directory / f"legacy_{legacy_hull_path.stem}.log",
                legacy_settings,
            )
        visual_mesh = _load_obj(visual_path)
        legacy_mesh = _load_obj(legacy_path)
        legacy_hull_mesh = _load_obj(legacy_hull_path)
        refined_mesh = _load_obj(refined_path)
        if len(legacy_hull_mesh.groups) != 1:
            raise RuntimeError(
                f"legacy diagnostic is not one convex hull: {specification.filename}"
            )
        uses_legacy_collision = LEGACY_HAND_LINK_NAME in specification.link_names
        active_mesh = legacy_hull_mesh if uses_legacy_collision else refined_mesh
        active_policy = (
            "legacy_single_hull"
            if uses_legacy_collision
            else "visual_mesh_vhacd_compound"
        )
        coverage = _coverage_statistics(visual_mesh, active_mesh)
        common_lower = np.minimum(
            np.min(legacy_hull_mesh.vertices, axis=0),
            np.min(active_mesh.vertices, axis=0),
        )
        common_upper = np.maximum(
            np.max(legacy_hull_mesh.vertices, axis=0),
            np.max(active_mesh.vertices, axis=0),
        )
        legacy_volume = _monte_carlo_union_volume(
            legacy_hull_mesh,
            common_lower,
            common_upper,
            seed=10_000 + mesh_index,
        )
        active_volume = _monte_carlo_union_volume(
            active_mesh,
            common_lower,
            common_upper,
            seed=10_000 + mesh_index,
        )
        row = {
            "mesh": specification.filename,
            "links": ";".join(specification.link_names),
            "visual_vertices": len(visual_mesh.vertices),
            "legacy_effective_hulls": len(legacy_hull_mesh.groups),
            "active_policy": active_policy,
            "active_hulls": len(active_mesh.groups),
            "active_vertices": len(active_mesh.vertices),
            "full_refined_alternative_hulls": len(refined_mesh.groups),
            "visual_vertices_within_1mm_ratio": coverage["within_1mm_ratio"],
            "visual_vertices_within_2mm_ratio": coverage["within_2mm_ratio"],
            "maximum_visual_vertex_violation_m": coverage[
                "outside_plane_violation_max_m"
            ],
            "legacy_effective_volume_m3_mc": legacy_volume,
            "active_volume_m3_mc": active_volume,
            "active_to_legacy_volume_ratio": (
                active_volume / legacy_volume if legacy_volume > 0.0 else float("nan")
            ),
            "generation_seconds": elapsed,
            "vhacd_settings": asdict(mesh_settings),
        }
        report_rows.append(row)
        report_meshes[specification.filename] = {
            "links": list(specification.link_names),
            "visual_source": str(visual_path.relative_to(PROJECT_ROOT)),
            "legacy_collision_source": str(legacy_path.relative_to(PROJECT_ROOT)),
            "active_policy": active_policy,
            "active_collision_source": (
                str(legacy_path.relative_to(PROJECT_ROOT))
                if uses_legacy_collision
                else str(refined_path.relative_to(PROJECT_ROOT))
            ),
            "full_refined_alternative": str(
                refined_path.relative_to(PROJECT_ROOT)
            ),
            "visual": _mesh_statistics(visual_mesh),
            "legacy_collision_obj": _mesh_statistics(legacy_mesh),
            "legacy_effective_single_hull": _mesh_statistics(legacy_hull_mesh),
            "active_collision_geometry": _mesh_statistics(active_mesh),
            "full_refined_alternative_geometry": _mesh_statistics(
                refined_mesh
            ),
            "active_visual_vertex_coverage": coverage,
            "monte_carlo_union_volume": {
                "legacy_effective_m3": legacy_volume,
                "active_m3": active_volume,
                "active_to_legacy_ratio": row[
                    "active_to_legacy_volume_ratio"
                ],
                "sample_count": 50_000,
            },
            "generation_seconds": elapsed,
        }

    derived_urdf_path = _build_derived_urdf(
        model_directory,
        output_filename=DERIVED_URDF_FILENAME,
        use_legacy_hand=True,
    )
    full_refined_urdf_path = _build_derived_urdf(
        model_directory,
        output_filename=FULL_REFINED_URDF_FILENAME,
        use_legacy_hand=False,
    )
    validation_client = connect_pybullet(gui=False)
    try:
        validation_body = load_panda(
            validation_client,
            urdf_path=derived_urdf_path,
        )
        reset_panda_collision_configuration(
            validation_body,
            DEFAULT_PANDA_ARM_CONFIGURATION,
            validation_client,
        )
        loaded_joint_count = pybullet.getNumJoints(
            validation_body,
            physicsClientId=validation_client,
        )
        full_refined_body = load_panda(
            validation_client,
            urdf_path=full_refined_urdf_path,
        )
        full_refined_joint_count = pybullet.getNumJoints(
            full_refined_body,
            physicsClientId=validation_client,
        )
    finally:
        pybullet.disconnect(physicsClientId=validation_client)
    if loaded_joint_count != 12 or full_refined_joint_count != 12:
        raise RuntimeError(
            "derived Panda has unexpected joint count: "
            f"hybrid={loaded_joint_count}, "
            f"full_refined={full_refined_joint_count}"
        )

    print("Rendering link and whole-robot comparisons...", flush=True)
    for specification in MESH_SPECIFICATIONS:
        uses_legacy_collision = (
            LEGACY_HAND_LINK_NAME in specification.link_names
        )
        _save_link_comparison_figure(
            figure_directory / f"{Path(specification.filename).stem}_comparison.png",
            specification,
            legacy_hull_directory / specification.filename,
            (
                legacy_hull_directory / specification.filename
                if uses_legacy_collision
                else collision_directory / specification.filename
            ),
            active_title=(
                "Active: legacy single hull"
                if uses_legacy_collision
                else "Active: refined convex compound"
            ),
        )
    _save_robot_overlay(
        figure_directory / "whole_robot_default_overlay.png",
        derived_urdf_path,
        collision_directory,
        legacy_hull_directory / "hand.obj",
        DEFAULT_PANDA_ARM_CONFIGURATION,
    )

    print("Running controlled 42-pair self-collision comparison...", flush=True)
    audit_rows, audit_summary = _run_self_collision_comparison(
        derived_urdf_path,
        sample_count=arguments.audit_samples,
        random_seed=arguments.random_seed,
    )
    _write_csv(output_directory / AUDIT_CSV_FILENAME, audit_rows)
    print("Running isolated hand-policy comparison...", flush=True)
    hand_policy_rows, hand_policy_summary = _run_hand_policy_comparison(
        full_refined_urdf_path,
        derived_urdf_path,
        sample_count=arguments.audit_samples,
        random_seed=arguments.random_seed,
    )
    _write_csv(
        output_directory / HAND_POLICY_CSV_FILENAME,
        hand_policy_rows,
    )
    _write_csv(output_directory / REPORT_CSV_FILENAME, report_rows)
    report = {
        "purpose": (
            "derived high-fidelity Panda collision geometry; original assets and "
            "src remain unchanged"
        ),
        "source_urdf": str(SOURCE_URDF_PATH.relative_to(PROJECT_ROOT)),
        "derived_urdf": str(derived_urdf_path.relative_to(PROJECT_ROOT)),
        "active_hand_policy": "legacy_single_hull",
        "full_refined_comparison_urdf": str(
            full_refined_urdf_path.relative_to(PROJECT_ROOT)
        ),
        "vhacd_default_settings": asdict(settings),
        "vhacd_hand_settings": asdict(BALANCED_HAND_VHACD_SETTINGS),
        "vhacd_link6_settings": asdict(BALANCED_LINK6_VHACD_SETTINGS),
        "mesh_count": len(MESH_SPECIFICATIONS),
        "collision_link_count": sum(
            len(specification.link_names) for specification in MESH_SPECIFICATIONS
        ),
        "loaded_joint_count": loaded_joint_count,
        "meshes": report_meshes,
        "self_collision_comparison": audit_summary,
        "hand_policy_comparison": hand_policy_summary,
        "important_limit": (
            "the previous 20 empirically disabled self-collision pairs were learned "
            "with the legacy geometry and must be re-audited before adopting this URDF"
        ),
    }
    report_path = output_directory / REPORT_JSON_FILENAME
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Derived URDF: {derived_urdf_path}")
    print(f"Full-refined comparison URDF: {full_refined_urdf_path}")
    print(f"Geometry report: {report_path}")
    print(f"Figures: {figure_directory}")


if __name__ == "__main__":
    main()
