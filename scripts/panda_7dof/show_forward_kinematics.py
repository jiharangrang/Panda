"""PyTorch Panda 순기구학을 PyBullet 기준 link frame과 비교한다."""

import argparse
import time

import numpy as np
import pybullet as pybullet
import torch

from snu_alcd.kinematics.panda_7dof import panda_link_transforms
from snu_alcd.simulation.panda_model import (
    DEFAULT_PANDA_ARM_CONFIGURATION,
    connect_pybullet,
    get_panda_link_world_transforms,
    load_panda,
    reset_panda_arm_configuration,
)


def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare differentiable Panda FK with PyBullet link frames."
    )
    parser.add_argument(
        "--direct",
        action="store_true",
        help="use headless PyBullet DIRECT mode and exit after validation",
    )
    return parser.parse_args()


def _draw_link_frames(
    link_transforms: np.ndarray,
    *,
    physics_client_id: int,
    axis_length: float = 0.08,
) -> None:
    """각 링크 원점에 RGB 순서의 x/y/z 좌표축을 그린다."""
    axis_colors = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    for transform in link_transforms:
        origin = transform[:3, 3]
        for axis_index, color in enumerate(axis_colors):
            endpoint = origin + axis_length * transform[:3, axis_index]
            pybullet.addUserDebugLine(
                origin.tolist(),
                endpoint.tolist(),
                lineColorRGB=color,
                lineWidth=3.0,
                physicsClientId=physics_client_id,
            )


def main() -> None:
    """기본 자세의 링크별 FK 오차를 출력하고 GUI에서는 좌표축을 그린다."""
    arguments = _parse_arguments()
    physics_client_id = connect_pybullet(gui=not arguments.direct)

    try:
        panda_body_id = load_panda(physics_client_id)
        reset_panda_arm_configuration(
            panda_body_id,
            DEFAULT_PANDA_ARM_CONFIGURATION,
            physics_client_id,
        )
        pybullet_transforms = get_panda_link_world_transforms(
            panda_body_id,
            physics_client_id,
        )
        joint_angles = torch.tensor(
            DEFAULT_PANDA_ARM_CONFIGURATION,
            dtype=torch.float64,
        )
        torch_transforms = panda_link_transforms(joint_angles).detach().numpy()

        print("Link-frame FK comparison:")
        for link_index, (torch_transform, pybullet_transform) in enumerate(
            zip(torch_transforms, pybullet_transforms, strict=True),
            start=1,
        ):
            position_error = np.linalg.norm(
                torch_transform[:3, 3] - pybullet_transform[:3, 3]
            )
            rotation_error = np.max(
                np.abs(
                    torch_transform[:3, :3]
                    - pybullet_transform[:3, :3]
                )
            )
            print(
                f"  panda_link{link_index}: "
                f"position_error={position_error:.3e} m, "
                f"max_rotation_error={rotation_error:.3e}"
            )
        print("Transform tensor shape:", torch_transforms.shape)

        if arguments.direct:
            return

        _draw_link_frames(
            torch_transforms,
            physics_client_id=physics_client_id,
        )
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
        print("빨강/초록/파랑 선은 각 링크 frame의 x/y/z축입니다.")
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
