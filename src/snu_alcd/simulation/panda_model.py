"""Franka Emika Panda URDF 로딩과 7자유도 팔 관절 상태 관리."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray
import pybullet as pybullet


PANDA_ARM_JOINT_NAMES = tuple(f"panda_joint{index}" for index in range(1, 8))
PANDA_FINGER_JOINT_NAMES = (
    "panda_finger_joint1",
    "panda_finger_joint2",
)
PANDA_ARM_COLLISION_LINK_NAMES = tuple(
    f"panda_link{index}" for index in range(1, 8)
)
PANDA_END_EFFECTOR_COLLISION_LINK_NAMES = (
    "panda_link7",
    "panda_hand",
    "panda_leftfinger",
    "panda_rightfinger",
)
PANDA_MOVING_COLLISION_LINK_NAMES = PANDA_ARM_COLLISION_LINK_NAMES + (
    "panda_hand",
    "panda_leftfinger",
    "panda_rightfinger",
)
PANDA_BASE_COLLISION_LINK_NAME = "panda_link0"
DEFAULT_PANDA_FINGER_POSITION = 0.0
DEFAULT_PANDA_ARM_CONFIGURATION = (
    0.0,
    -np.pi / 4.0,
    0.0,
    -3.0 * np.pi / 4.0,
    0.0,
    np.pi / 2.0,
    np.pi / 4.0,
)
_PANDA_MODEL_DIRECTORY = (
    Path(__file__).resolve().parents[3]
    / "assets"
    / "robots"
    / "franka_panda"
)
LEGACY_PANDA_URDF_PATH = _PANDA_MODEL_DIRECTORY / "panda.urdf"
DEFAULT_PANDA_URDF_PATH = _PANDA_MODEL_DIRECTORY / "panda_vhacd.urdf"


@dataclass(frozen=True)
class PandaArmJoint:
    """PyBullet에 로딩된 Panda 팔 관절 하나의 고정 메타데이터."""

    index: int
    name: str
    lower_limit: float
    upper_limit: float


@dataclass(frozen=True)
class PandaCollisionLink:
    """PyBullet body 안에서 충돌 형상을 가진 Panda 링크 하나."""

    name: str
    index: int


def connect_pybullet(*, gui: bool = False) -> int:
    """GUI 또는 headless DIRECT 모드의 새 PyBullet client를 연결한다."""
    if not isinstance(gui, bool):
        raise TypeError("gui must be a bool")

    connection_mode = pybullet.GUI if gui else pybullet.DIRECT
    physics_client_id = int(pybullet.connect(connection_mode))
    if physics_client_id < 0:
        mode_name = "GUI" if gui else "DIRECT"
        raise RuntimeError(f"failed to connect to PyBullet in {mode_name} mode")

    return physics_client_id


def _validated_vector(
    values: ArrayLike,
    *,
    shape: tuple[int, ...],
    name: str,
) -> NDArray[np.float64]:
    """PyBullet에 넘길 고정 길이 유한 실수 벡터를 검증한다."""
    vector = np.asarray(values, dtype=float)
    if vector.shape != shape:
        raise ValueError(f"{name} must have shape {shape}")
    if not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must contain only finite values")

    return vector


def _resolved_urdf_path(urdf_path: str | Path | None) -> Path:
    """기본 또는 사용자 지정 Panda URDF 경로를 검증한다."""
    path = DEFAULT_PANDA_URDF_PATH if urdf_path is None else Path(urdf_path)
    resolved_path = path.expanduser().resolve()
    if not resolved_path.is_file():
        raise FileNotFoundError(f"Panda URDF does not exist: {resolved_path}")

    return resolved_path


def load_panda(
    physics_client_id: int,
    *,
    urdf_path: str | Path | None = None,
    base_position: ArrayLike = (0.0, 0.0, 0.0),
    base_orientation: ArrayLike = (0.0, 0.0, 0.0, 1.0),
    use_fixed_base: bool = True,
) -> int:
    """Panda URDF를 로딩하고 7개 팔 관절 계약을 검증한다."""
    if not isinstance(use_fixed_base, bool):
        raise TypeError("use_fixed_base must be a bool")

    path = _resolved_urdf_path(urdf_path)
    position = _validated_vector(
        base_position,
        shape=(3,),
        name="base_position",
    )
    orientation = _validated_vector(
        base_orientation,
        shape=(4,),
        name="base_orientation",
    )
    if np.linalg.norm(orientation) == 0.0:
        raise ValueError("base_orientation quaternion must be non-zero")

    body_id = int(
        pybullet.loadURDF(
            str(path),
            basePosition=position.tolist(),
            baseOrientation=orientation.tolist(),
            useFixedBase=use_fixed_base,
            flags=pybullet.URDF_USE_INERTIA_FROM_FILE,
            physicsClientId=physics_client_id,
        )
    )
    if body_id < 0:
        raise RuntimeError(f"failed to load Panda URDF: {path}")

    try:
        get_panda_arm_joints(body_id, physics_client_id)
    except Exception:
        pybullet.removeBody(body_id, physicsClientId=physics_client_id)
        raise

    return body_id


def get_panda_arm_joints(
    body_id: int,
    physics_client_id: int,
) -> tuple[PandaArmJoint, ...]:
    """URDF 이름 순서대로 Panda 팔 관절 7개의 메타데이터를 반환한다."""
    joints_by_name: dict[str, PandaArmJoint] = {}
    number_of_joints = pybullet.getNumJoints(
        body_id,
        physicsClientId=physics_client_id,
    )

    for joint_index in range(number_of_joints):
        joint_info = pybullet.getJointInfo(
            body_id,
            joint_index,
            physicsClientId=physics_client_id,
        )
        joint_name = joint_info[1].decode("utf-8")
        if joint_name not in PANDA_ARM_JOINT_NAMES:
            continue
        if joint_name in joints_by_name:
            raise RuntimeError(f"duplicate Panda arm joint name: {joint_name}")
        if joint_info[2] != pybullet.JOINT_REVOLUTE:
            raise RuntimeError(f"Panda arm joint is not revolute: {joint_name}")

        joints_by_name[joint_name] = PandaArmJoint(
            index=joint_index,
            name=joint_name,
            lower_limit=float(joint_info[8]),
            upper_limit=float(joint_info[9]),
        )

    missing_names = [
        name for name in PANDA_ARM_JOINT_NAMES if name not in joints_by_name
    ]
    if missing_names:
        missing_text = ", ".join(missing_names)
        raise RuntimeError(f"Panda URDF is missing arm joints: {missing_text}")

    return tuple(joints_by_name[name] for name in PANDA_ARM_JOINT_NAMES)


def get_panda_arm_joint_indices(
    body_id: int,
    physics_client_id: int,
) -> tuple[int, ...]:
    """Panda 팔 관절 7개의 PyBullet index를 이름 순서대로 반환한다."""
    return tuple(
        joint.index
        for joint in get_panda_arm_joints(body_id, physics_client_id)
    )


def get_panda_finger_joint_indices(
    body_id: int,
    physics_client_id: int,
) -> tuple[int, int]:
    """두 prismatic finger joint index를 URDF 이름 순서로 반환한다."""
    indices_by_name: dict[str, int] = {}
    number_of_joints = pybullet.getNumJoints(
        body_id,
        physicsClientId=physics_client_id,
    )

    for joint_index in range(number_of_joints):
        joint_info = pybullet.getJointInfo(
            body_id,
            joint_index,
            physicsClientId=physics_client_id,
        )
        joint_name = joint_info[1].decode("utf-8")
        if joint_name not in PANDA_FINGER_JOINT_NAMES:
            continue
        if joint_info[2] != pybullet.JOINT_PRISMATIC:
            raise RuntimeError(f"Panda finger joint is not prismatic: {joint_name}")
        indices_by_name[joint_name] = joint_index

    missing_names = [
        name for name in PANDA_FINGER_JOINT_NAMES if name not in indices_by_name
    ]
    if missing_names:
        missing_text = ", ".join(missing_names)
        raise RuntimeError(f"Panda URDF is missing finger joints: {missing_text}")

    return (
        indices_by_name[PANDA_FINGER_JOINT_NAMES[0]],
        indices_by_name[PANDA_FINGER_JOINT_NAMES[1]],
    )


def get_panda_collision_links(
    body_id: int,
    physics_client_id: int,
) -> tuple[PandaCollisionLink, ...]:
    """팔, hand와 두 finger의 충돌 링크를 고정된 순서로 반환한다."""
    links_by_name: dict[str, PandaCollisionLink] = {}
    number_of_joints = pybullet.getNumJoints(
        body_id,
        physicsClientId=physics_client_id,
    )

    for joint_index in range(number_of_joints):
        joint_info = pybullet.getJointInfo(
            body_id,
            joint_index,
            physicsClientId=physics_client_id,
        )
        link_name = joint_info[12].decode("utf-8")
        if link_name not in PANDA_MOVING_COLLISION_LINK_NAMES:
            continue
        links_by_name[link_name] = PandaCollisionLink(
            name=link_name,
            index=joint_index,
        )

    missing_names = [
        name
        for name in PANDA_MOVING_COLLISION_LINK_NAMES
        if name not in links_by_name
    ]
    if missing_names:
        missing_text = ", ".join(missing_names)
        raise RuntimeError(f"Panda URDF is missing collision links: {missing_text}")

    return tuple(
        links_by_name[name] for name in PANDA_MOVING_COLLISION_LINK_NAMES
    )


def get_panda_arm_joint_limits(
    body_id: int,
    physics_client_id: int,
) -> NDArray[np.float64]:
    """Panda 팔의 하한·상한을 담은 ``(7, 2)`` 행렬을 반환한다."""
    return np.asarray(
        [
            (joint.lower_limit, joint.upper_limit)
            for joint in get_panda_arm_joints(body_id, physics_client_id)
        ],
        dtype=float,
    )


def _validated_arm_configuration(
    joint_angles: ArrayLike,
    *,
    joints: Sequence[PandaArmJoint],
) -> NDArray[np.float64]:
    """Panda 팔 관절각의 형태·유한성·URDF 관절 한계를 검증한다."""
    angles = _validated_vector(
        joint_angles,
        shape=(len(PANDA_ARM_JOINT_NAMES),),
        name="joint_angles",
    )
    lower_limits = np.asarray([joint.lower_limit for joint in joints])
    upper_limits = np.asarray([joint.upper_limit for joint in joints])
    outside_limits = (angles < lower_limits) | (angles > upper_limits)
    if np.any(outside_limits):
        invalid_index = int(np.flatnonzero(outside_limits)[0])
        joint = joints[invalid_index]
        raise ValueError(
            f"joint_angles[{invalid_index}] for {joint.name} must be within "
            f"[{joint.lower_limit}, {joint.upper_limit}]"
        )

    return angles


def reset_panda_arm_configuration(
    body_id: int,
    joint_angles: ArrayLike,
    physics_client_id: int,
) -> None:
    """동역학을 진행하지 않고 Panda 팔의 7개 관절각을 즉시 설정한다."""
    joints = get_panda_arm_joints(body_id, physics_client_id)
    angles = _validated_arm_configuration(joint_angles, joints=joints)

    for joint, angle in zip(joints, angles, strict=True):
        pybullet.resetJointState(
            body_id,
            joint.index,
            targetValue=float(angle),
            targetVelocity=0.0,
            physicsClientId=physics_client_id,
        )


def reset_panda_gripper_configuration(
    body_id: int,
    physics_client_id: int,
    *,
    finger_position: float = DEFAULT_PANDA_FINGER_POSITION,
) -> None:
    """두 finger joint를 같은 고정 위치로 즉시 설정한다."""
    position = float(finger_position)
    if not np.isfinite(position):
        raise ValueError("finger_position must be finite")

    joint_indices = get_panda_finger_joint_indices(
        body_id,
        physics_client_id,
    )
    for joint_index in joint_indices:
        joint_info = pybullet.getJointInfo(
            body_id,
            joint_index,
            physicsClientId=physics_client_id,
        )
        lower_limit = float(joint_info[8])
        upper_limit = float(joint_info[9])
        if position < lower_limit or position > upper_limit:
            joint_name = joint_info[1].decode("utf-8")
            raise ValueError(
                f"finger_position for {joint_name} must be within "
                f"[{lower_limit}, {upper_limit}]"
            )

    for joint_index in joint_indices:
        pybullet.resetJointState(
            body_id,
            joint_index,
            targetValue=position,
            targetVelocity=0.0,
            physicsClientId=physics_client_id,
        )


def reset_panda_collision_configuration(
    body_id: int,
    joint_angles: ArrayLike,
    physics_client_id: int,
    *,
    finger_position: float = DEFAULT_PANDA_FINGER_POSITION,
) -> None:
    """팔 관절각과 실험에서 고정할 gripper 위치를 함께 설정한다."""
    reset_panda_arm_configuration(
        body_id,
        joint_angles,
        physics_client_id,
    )
    reset_panda_gripper_configuration(
        body_id,
        physics_client_id,
        finger_position=finger_position,
    )


def get_panda_arm_configuration(
    body_id: int,
    physics_client_id: int,
) -> NDArray[np.float64]:
    """현재 Panda 팔 관절각을 이름 순서의 ``(7,)`` 벡터로 반환한다."""
    indices = get_panda_arm_joint_indices(body_id, physics_client_id)
    states = pybullet.getJointStates(
        body_id,
        indices,
        physicsClientId=physics_client_id,
    )
    return np.asarray([state[0] for state in states], dtype=float)


def get_panda_gripper_configuration(
    body_id: int,
    physics_client_id: int,
) -> NDArray[np.float64]:
    """현재 두 finger joint 위치를 ``(2,)`` 벡터로 반환한다."""
    indices = get_panda_finger_joint_indices(body_id, physics_client_id)
    states = pybullet.getJointStates(
        body_id,
        indices,
        physicsClientId=physics_client_id,
    )
    return np.asarray([state[0] for state in states], dtype=float)


def get_panda_link_world_transforms(
    body_id: int,
    physics_client_id: int,
) -> NDArray[np.float64]:
    """`panda_link1`부터 `panda_link7`까지의 월드 자세를 반환한다.

    반환 형태는 ``(7, 4, 4)``이다. PyBullet ``getLinkState``의 질량중심
    자세가 아니라 URDF link frame의 월드 자세를 사용하므로, 별도의
    PyTorch 순기구학 구현을 검증하는 기준값으로 사용할 수 있다.
    """
    joints = get_panda_arm_joints(body_id, physics_client_id)
    transforms = np.repeat(np.eye(4, dtype=float)[None, ...], len(joints), axis=0)

    for transform, joint in zip(transforms, joints, strict=True):
        link_state = pybullet.getLinkState(
            body_id,
            joint.index,
            computeForwardKinematics=True,
            physicsClientId=physics_client_id,
        )
        link_frame_position = np.asarray(link_state[4], dtype=float)
        link_frame_orientation = link_state[5]
        link_frame_rotation = np.asarray(
            pybullet.getMatrixFromQuaternion(link_frame_orientation),
            dtype=float,
        ).reshape(3, 3)

        transform[:3, :3] = link_frame_rotation
        transform[:3, 3] = link_frame_position

    return transforms
