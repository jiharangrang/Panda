"""프로젝트에 포함된 Panda URDF와 7개 팔 관절 계약을 확인한다."""

import argparse
import time

import numpy as np
import pybullet as pybullet

from snu_alcd.simulation.panda_model import (
    DEFAULT_PANDA_ARM_CONFIGURATION,
    connect_pybullet,
    get_panda_arm_configuration,
    get_panda_arm_joint_limits,
    get_panda_arm_joints,
    load_panda,
    reset_panda_arm_configuration,
)


def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Load the vendored Panda URDF and inspect its arm joints."
    )
    parser.add_argument(
        "--direct",
        action="store_true",
        help="use headless PyBullet DIRECT mode and exit after validation",
    )
    return parser.parse_args()


def main() -> None:
    """Panda를 기본 자세로 로딩하고 관절 메타데이터를 출력한다."""
    arguments = _parse_arguments()
    physics_client_id = connect_pybullet(gui=not arguments.direct)

    try:
        panda_body_id = load_panda(physics_client_id)
        reset_panda_arm_configuration(
            panda_body_id,
            DEFAULT_PANDA_ARM_CONFIGURATION,
            physics_client_id,
        )

        joints = get_panda_arm_joints(panda_body_id, physics_client_id)
        joint_limits = get_panda_arm_joint_limits(
            panda_body_id,
            physics_client_id,
        )
        joint_angles = get_panda_arm_configuration(
            panda_body_id,
            physics_client_id,
        )

        print(f"Panda body id: {panda_body_id}")
        print("Arm joints:")
        for joint, limits, angle in zip(
            joints,
            joint_limits,
            joint_angles,
            strict=True,
        ):
            print(
                f"  {joint.name}: index={joint.index}, "
                f"limits=[{limits[0]:.4f}, {limits[1]:.4f}], "
                f"q={angle:.4f} rad"
            )
        print("Joint limit matrix shape:", joint_limits.shape)
        print("Configuration shape:", joint_angles.shape)

        if arguments.direct:
            return

        pybullet.configureDebugVisualizer(
            pybullet.COV_ENABLE_GUI,
            0,
            physicsClientId=physics_client_id,
        )
        pybullet.resetDebugVisualizerCamera(
            cameraDistance=1.6,
            cameraYaw=45.0,
            cameraPitch=-25.0,
            cameraTargetPosition=(0.0, 0.0, 0.5),
            physicsClientId=physics_client_id,
        )
        print("PyBullet GUI를 닫거나 Ctrl-C를 누르면 종료됩니다.")
        while pybullet.isConnected(physics_client_id):
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        if pybullet.isConnected(physics_client_id):
            pybullet.disconnect(physicsClientId=physics_client_id)


if __name__ == "__main__":
    main()
