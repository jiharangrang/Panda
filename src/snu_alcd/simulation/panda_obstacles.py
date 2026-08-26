"""Panda 충돌거리 실험에 사용하는 고정 compound 장애물 장면."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
import pybullet as pybullet


def _validated_vector(
    values: ArrayLike,
    *,
    shape: tuple[int, ...],
    name: str,
) -> np.ndarray:
    """고정 길이 유한 실수 벡터를 검증한다."""
    vector = np.asarray(values, dtype=float)
    if vector.shape != shape:
        raise ValueError(f"{name} must have shape {shape}")
    if not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must contain only finite values")

    return vector


def _normalized_quaternion(values: ArrayLike, *, name: str) -> tuple[float, ...]:
    """유한한 quaternion을 검증하고 단위 quaternion으로 정규화한다."""
    quaternion = _validated_vector(values, shape=(4,), name=name)
    quaternion_norm = float(np.linalg.norm(quaternion))
    if quaternion_norm == 0.0:
        raise ValueError(f"{name} quaternion must be non-zero")

    return tuple((quaternion / quaternion_norm).tolist())


@dataclass(frozen=True)
class BoxComponent:
    """compound 장애물 안에 들어가는 직육면체 component 하나."""

    half_extents: ArrayLike
    local_position: ArrayLike
    local_orientation: ArrayLike = (0.0, 0.0, 0.0, 1.0)
    rgba_color: ArrayLike | None = None

    def __post_init__(self) -> None:
        """component 기하를 PyBullet에 전달할 tuple로 정규화한다."""
        half_extents = _validated_vector(
            self.half_extents,
            shape=(3,),
            name="half_extents",
        )
        if np.any(half_extents <= 0.0):
            raise ValueError("half_extents must contain only positive values")

        local_position = _validated_vector(
            self.local_position,
            shape=(3,),
            name="local_position",
        )
        local_orientation = _normalized_quaternion(
            self.local_orientation,
            name="local_orientation",
        )
        rgba_color: tuple[float, ...] | None = None
        if self.rgba_color is not None:
            color = _validated_vector(
                self.rgba_color,
                shape=(4,),
                name="rgba_color",
            )
            if np.any((color < 0.0) | (color > 1.0)):
                raise ValueError("rgba_color values must be within [0, 1]")
            rgba_color = tuple(color.tolist())

        object.__setattr__(self, "half_extents", tuple(half_extents.tolist()))
        object.__setattr__(
            self,
            "local_position",
            tuple(local_position.tolist()),
        )
        object.__setattr__(self, "local_orientation", local_orientation)
        object.__setattr__(self, "rgba_color", rgba_color)


@dataclass(frozen=True)
class CompoundBoxObstacle:
    """여러 box component를 하나의 PyBullet body로 묶은 고정 장애물."""

    name: str
    components: Sequence[BoxComponent]
    base_position: ArrayLike
    base_orientation: ArrayLike = (0.0, 0.0, 0.0, 1.0)
    rgba_color: ArrayLike = (0.75, 0.75, 0.75, 0.85)

    def __post_init__(self) -> None:
        """장애물 구성과 월드 자세·표시 색상을 검증한다."""
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be a non-empty string")

        components = tuple(self.components)
        if not components:
            raise ValueError("components must contain at least one BoxComponent")
        if not all(isinstance(component, BoxComponent) for component in components):
            raise TypeError("components must contain only BoxComponent values")

        base_position = _validated_vector(
            self.base_position,
            shape=(3,),
            name="base_position",
        )
        base_orientation = _normalized_quaternion(
            self.base_orientation,
            name="base_orientation",
        )
        rgba_color = _validated_vector(
            self.rgba_color,
            shape=(4,),
            name="rgba_color",
        )
        if np.any((rgba_color < 0.0) | (rgba_color > 1.0)):
            raise ValueError("rgba_color values must be within [0, 1]")

        object.__setattr__(self, "name", self.name.strip())
        object.__setattr__(self, "components", components)
        object.__setattr__(self, "base_position", tuple(base_position.tolist()))
        object.__setattr__(self, "base_orientation", base_orientation)
        object.__setattr__(self, "rgba_color", tuple(rgba_color.tolist()))


# 빨간 작업대: 수평 판과 그 위의 돌출 직육면체가 겹쳐진 단일 body다.
RED_WORKBENCH_OBSTACLE = CompoundBoxObstacle(
    name="red_workbench",
    components=(
        BoxComponent(
            half_extents=(0.40, 0.50, 0.025),
            local_position=(0.0, 0.0, 0.0),
        ),
        BoxComponent(
            half_extents=(0.11, 0.13, 0.09),
            local_position=(0.05, -0.20, 0.115),
        ),
    ),
    base_position=(0.55, 0.0, 0.12),
    rgba_color=(0.82, 0.25, 0.25, 0.88),
)


def _cubby_shelf_components() -> tuple[BoxComponent, ...]:
    """깊이가 있는 3x3 격자 책장을 구성하는 box component를 만든다."""
    components = [
        # 뒤판
        BoxComponent(
            half_extents=(0.36, 0.015, 0.36),
            local_position=(0.0, 0.075, 0.0),
            rgba_color=(0.10, 0.18, 0.45, 0.90),
        ),
        # 좌우 외곽 기둥
        BoxComponent(
            half_extents=(0.030, 0.09, 0.36),
            local_position=(-0.330, 0.0, 0.0),
        ),
        BoxComponent(
            half_extents=(0.030, 0.09, 0.36),
            local_position=(0.330, 0.0, 0.0),
        ),
    ]
    # 아래판·두 선반·윗판
    components.extend(
        BoxComponent(
            half_extents=(0.36, 0.09, 0.020),
            local_position=(0.0, 0.0, height),
        )
        for height in (-0.340, -0.113, 0.113, 0.340)
    )
    # 세 열을 만드는 두 세로 칸막이
    components.extend(
        BoxComponent(
            half_extents=(0.022, 0.09, 0.340),
            local_position=(horizontal_position, 0.0, 0.0),
        )
        for horizontal_position in (-0.112, 0.112)
    )
    return tuple(components)


# 파란 책장: 뒤판·외곽·칸막이 9개 component가 하나의 body를 이룬다.
BLUE_CUBBY_SHELF_OBSTACLE = CompoundBoxObstacle(
    name="blue_cubby_shelf",
    components=_cubby_shelf_components(),
    base_position=(0.0, 0.55, 0.50),
    rgba_color=(0.20, 0.35, 0.75, 0.82),
)

DEFAULT_PANDA_COMPOUND_OBSTACLES = (
    RED_WORKBENCH_OBSTACLE,
    BLUE_CUBBY_SHELF_OBSTACLE,
)

# 빨간 작업대만 관통하는 재현 가능한 확인 자세다.
PANDA_WORKBENCH_COLLISION_CONFIGURATION = (
    0.047888997,
    1.164036870,
    -0.477305004,
    -2.115880326,
    0.437815228,
    0.412426551,
    1.072784596,
)

# 파란 격자 책장만 관통하는 재현 가능한 확인 자세다.
PANDA_SHELF_COLLISION_CONFIGURATION = (
    -2.706106873,
    -0.859754128,
    -2.190817280,
    -1.412174354,
    1.264755435,
    2.583001655,
    -2.151499943,
)


def load_compound_box_obstacles(
    physics_client_id: int,
    obstacles: Sequence[
        CompoundBoxObstacle
    ] = DEFAULT_PANDA_COMPOUND_OBSTACLES,
) -> tuple[int, ...]:
    """compound 장애물을 로딩하고 각 장애물의 단일 body id를 반환한다."""
    obstacle_specs = tuple(obstacles)
    if not obstacle_specs:
        raise ValueError(
            "obstacles must contain at least one CompoundBoxObstacle"
        )
    if not all(
        isinstance(obstacle, CompoundBoxObstacle)
        for obstacle in obstacle_specs
    ):
        raise TypeError(
            "obstacles must contain only CompoundBoxObstacle values"
        )

    body_ids: list[int] = []
    try:
        for obstacle in obstacle_specs:
            number_of_components = len(obstacle.components)
            shape_types = [pybullet.GEOM_BOX] * number_of_components
            half_extents = [
                component.half_extents for component in obstacle.components
            ]
            local_positions = [
                component.local_position for component in obstacle.components
            ]
            local_orientations = [
                component.local_orientation for component in obstacle.components
            ]
            rgba_colors = [
                (
                    component.rgba_color
                    if component.rgba_color is not None
                    else obstacle.rgba_color
                )
                for component in obstacle.components
            ]

            collision_shape_id = pybullet.createCollisionShapeArray(
                shapeTypes=shape_types,
                halfExtents=half_extents,
                collisionFramePositions=local_positions,
                collisionFrameOrientations=local_orientations,
                physicsClientId=physics_client_id,
            )
            visual_shape_id = pybullet.createVisualShapeArray(
                shapeTypes=shape_types,
                halfExtents=half_extents,
                rgbaColors=rgba_colors,
                visualFramePositions=local_positions,
                visualFrameOrientations=local_orientations,
                physicsClientId=physics_client_id,
            )
            body_id = int(
                pybullet.createMultiBody(
                    baseMass=0.0,
                    baseCollisionShapeIndex=collision_shape_id,
                    baseVisualShapeIndex=visual_shape_id,
                    basePosition=obstacle.base_position,
                    baseOrientation=obstacle.base_orientation,
                    physicsClientId=physics_client_id,
                )
            )
            if body_id < 0:
                raise RuntimeError(
                    f"failed to load compound obstacle: {obstacle.name}"
                )
            body_ids.append(body_id)
    except Exception:
        for body_id in body_ids:
            pybullet.removeBody(body_id, physicsClientId=physics_client_id)
        raise

    return tuple(body_ids)
