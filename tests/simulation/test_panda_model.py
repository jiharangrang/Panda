"""Panda URDF 로더와 7자유도 팔 관절 계약 테스트."""

from pathlib import Path
import xml.etree.ElementTree as element_tree

import numpy as np
import pybullet as pybullet
import pytest

from snu_alcd.simulation.panda_model import (
    DEFAULT_PANDA_ARM_CONFIGURATION,
    DEFAULT_PANDA_FINGER_POSITION,
    DEFAULT_PANDA_URDF_PATH,
    LEGACY_PANDA_URDF_PATH,
    PANDA_ARM_JOINT_NAMES,
    PANDA_MOVING_COLLISION_LINK_NAMES,
    connect_pybullet,
    get_panda_arm_configuration,
    get_panda_arm_joint_indices,
    get_panda_arm_joint_limits,
    get_panda_arm_joints,
    get_panda_collision_links,
    get_panda_finger_joint_indices,
    get_panda_gripper_configuration,
    get_panda_link_world_transforms,
    load_panda,
    reset_panda_arm_configuration,
    reset_panda_collision_configuration,
    reset_panda_gripper_configuration,
)


@pytest.fixture
def physics_client_id() -> int:
    """테스트마다 독립적인 headless PyBullet client를 제공한다."""
    client_id = connect_pybullet(gui=False)
    yield client_id
    if pybullet.isConnected(client_id):
        pybullet.disconnect(physicsClientId=client_id)


def test_vendored_panda_urdf_exists_with_license() -> None:
    """기본 hybrid·비교용 legacy 모델과 라이선스가 모두 존재한다."""
    assert DEFAULT_PANDA_URDF_PATH.name == "panda_vhacd.urdf"
    assert DEFAULT_PANDA_URDF_PATH.is_file()
    assert LEGACY_PANDA_URDF_PATH.name == "panda.urdf"
    assert LEGACY_PANDA_URDF_PATH.is_file()
    assert (DEFAULT_PANDA_URDF_PATH.parent / "LICENSE.txt").is_file()


def test_default_urdf_uses_approved_hybrid_collision_geometry() -> None:
    """link0~7·finger는 개선 mesh, hand는 기존 단일 hull을 사용한다."""
    robot = element_tree.parse(DEFAULT_PANDA_URDF_PATH).getroot()
    collision_meshes = {
        link.attrib["name"]: link.find("collision/geometry/mesh").attrib[
            "filename"
        ]
        for link in robot.findall("link")
        if link.find("collision/geometry/mesh") is not None
    }

    for link_index in range(8):
        link_name = f"panda_link{link_index}"
        assert collision_meshes[link_name] == (
            f"package://meshes/collision_vhacd/link{link_index}.obj"
        )
    assert collision_meshes["panda_hand"] == (
        "package://meshes/collision/hand.obj"
    )
    assert collision_meshes["panda_leftfinger"] == (
        "package://meshes/collision_vhacd/finger.obj"
    )
    assert collision_meshes["panda_rightfinger"] == (
        "package://meshes/collision_vhacd/finger.obj"
    )


def test_default_and_legacy_models_share_kinematic_contract(
    physics_client_id: int,
) -> None:
    """충돌 형상 교체가 관절 한계와 link frame 기구학을 바꾸지 않는다."""
    default_body_id = load_panda(physics_client_id)
    legacy_body_id = load_panda(
        physics_client_id,
        urdf_path=LEGACY_PANDA_URDF_PATH,
    )

    for body_id in (default_body_id, legacy_body_id):
        reset_panda_collision_configuration(
            body_id,
            DEFAULT_PANDA_ARM_CONFIGURATION,
            physics_client_id,
        )

    np.testing.assert_allclose(
        get_panda_arm_joint_limits(default_body_id, physics_client_id),
        get_panda_arm_joint_limits(legacy_body_id, physics_client_id),
    )
    np.testing.assert_allclose(
        get_panda_link_world_transforms(default_body_id, physics_client_id),
        get_panda_link_world_transforms(legacy_body_id, physics_client_id),
        atol=1.0e-9,
    )


def test_load_panda_exposes_expected_arm_joint_contract(
    physics_client_id: int,
) -> None:
    """URDF가 이름 순서대로 7개 revolute 팔 관절을 제공한다."""
    body_id = load_panda(physics_client_id)
    joints = get_panda_arm_joints(body_id, physics_client_id)

    assert tuple(joint.name for joint in joints) == PANDA_ARM_JOINT_NAMES
    assert get_panda_arm_joint_indices(body_id, physics_client_id) == tuple(
        range(7)
    )
    assert pybullet.getDynamicsInfo(
        body_id,
        -1,
        physicsClientId=physics_client_id,
    )[0] == 0.0
    assert all(
        pybullet.getJointInfo(
            body_id,
            joint.index,
            physicsClientId=physics_client_id,
        )[2]
        == pybullet.JOINT_REVOLUTE
        for joint in joints
    )


def test_panda_joint_limits_match_vendored_urdf(
    physics_client_id: int,
) -> None:
    """관절 한계 행렬이 URDF의 7개 팔 관절 값을 보존한다."""
    body_id = load_panda(physics_client_id)

    expected_limits = np.asarray(
        [
            (-2.9671, 2.9671),
            (-1.8326, 1.8326),
            (-2.9671, 2.9671),
            (-3.1416, 0.0),
            (-2.9671, 2.9671),
            (-0.0873, 3.8223),
            (-2.9671, 2.9671),
        ]
    )
    limits = get_panda_arm_joint_limits(body_id, physics_client_id)

    assert limits.shape == (7, 2)
    np.testing.assert_allclose(limits, expected_limits)


def test_reset_and_read_panda_arm_configuration_round_trip(
    physics_client_id: int,
) -> None:
    """유효한 ``(7,)`` 관절각을 설정한 뒤 같은 순서로 읽는다."""
    body_id = load_panda(physics_client_id)

    reset_panda_arm_configuration(
        body_id,
        DEFAULT_PANDA_ARM_CONFIGURATION,
        physics_client_id,
    )
    actual_angles = get_panda_arm_configuration(body_id, physics_client_id)

    assert actual_angles.shape == (7,)
    np.testing.assert_allclose(actual_angles, DEFAULT_PANDA_ARM_CONFIGURATION)


def test_collision_links_include_arm_hand_and_both_fingers(
    physics_client_id: int,
) -> None:
    """외부충돌 링크 집합은 움직이는 형상 10개를 포함한다."""
    body_id = load_panda(physics_client_id)

    collision_links = get_panda_collision_links(body_id, physics_client_id)

    assert tuple(link.name for link in collision_links) == (
        PANDA_MOVING_COLLISION_LINK_NAMES
    )
    assert tuple(link.index for link in collision_links) == (
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        8,
        9,
        10,
    )


def test_collision_configuration_resets_fixed_gripper_position(
    physics_client_id: int,
) -> None:
    """팔 자세를 바꿀 때 두 finger를 기본 고정 위치로 되돌린다."""
    body_id = load_panda(physics_client_id)
    reset_panda_gripper_configuration(
        body_id,
        physics_client_id,
        finger_position=0.04,
    )
    np.testing.assert_allclose(
        get_panda_gripper_configuration(body_id, physics_client_id),
        (0.04, 0.04),
    )

    reset_panda_collision_configuration(
        body_id,
        DEFAULT_PANDA_ARM_CONFIGURATION,
        physics_client_id,
    )

    np.testing.assert_allclose(
        get_panda_gripper_configuration(body_id, physics_client_id),
        (DEFAULT_PANDA_FINGER_POSITION, DEFAULT_PANDA_FINGER_POSITION),
    )
    assert get_panda_finger_joint_indices(
        body_id,
        physics_client_id,
    ) == (9, 10)


@pytest.mark.parametrize("finger_position", [-0.001, 0.041, np.nan])
def test_gripper_reset_rejects_invalid_fixed_position(
    physics_client_id: int,
    finger_position: float,
) -> None:
    """범위 밖이거나 유한하지 않은 finger 위치를 거부한다."""
    body_id = load_panda(physics_client_id)

    with pytest.raises(ValueError, match="finger_position"):
        reset_panda_gripper_configuration(
            body_id,
            physics_client_id,
            finger_position=finger_position,
        )


@pytest.mark.parametrize(
    "invalid_angles",
    [
        np.zeros(6),
        np.zeros((1, 7)),
        np.asarray([0.0, 0.0, 0.0, -1.0, 0.0, np.nan, 0.0]),
    ],
)
def test_reset_rejects_invalid_arm_configuration_shape_or_values(
    physics_client_id: int,
    invalid_angles: np.ndarray,
) -> None:
    """형태가 다르거나 유한하지 않은 관절각은 시뮬레이터에 전달하지 않는다."""
    body_id = load_panda(physics_client_id)

    with pytest.raises(ValueError):
        reset_panda_arm_configuration(
            body_id,
            invalid_angles,
            physics_client_id,
        )


def test_reset_rejects_joint_angle_outside_urdf_limit(
    physics_client_id: int,
) -> None:
    """URDF 관절 한계를 벗어나는 자세를 명시적으로 거부한다."""
    body_id = load_panda(physics_client_id)
    invalid_angles = np.asarray(DEFAULT_PANDA_ARM_CONFIGURATION)
    invalid_angles[3] = 0.1

    with pytest.raises(ValueError, match="panda_joint4"):
        reset_panda_arm_configuration(
            body_id,
            invalid_angles,
            physics_client_id,
        )


def test_load_panda_rejects_missing_urdf(
    physics_client_id: int,
    tmp_path: Path,
) -> None:
    """존재하지 않는 사용자 지정 모델 경로는 즉시 알려준다."""
    missing_path = tmp_path / "missing_panda.urdf"

    with pytest.raises(FileNotFoundError, match="Panda URDF does not exist"):
        load_panda(physics_client_id, urdf_path=missing_path)
