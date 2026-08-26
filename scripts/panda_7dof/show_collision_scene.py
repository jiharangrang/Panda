"""Panda의 고정 box 장애물 장면과 PyBullet signed distance를 확인한다."""

import argparse
import time

import numpy as np
import pybullet as pybullet

from snu_alcd.collision.panda_pybullet import (
    closest_panda_obstacle_point,
    pairwise_panda_obstacle_distances,
)
from snu_alcd.simulation.panda_model import (
    DEFAULT_PANDA_ARM_CONFIGURATION,
    connect_pybullet,
    load_panda,
    reset_panda_collision_configuration,
)
from snu_alcd.simulation.panda_obstacles import (
    DEFAULT_PANDA_COMPOUND_OBSTACLES,
    PANDA_SHELF_COLLISION_CONFIGURATION,
    PANDA_WORKBENCH_COLLISION_CONFIGURATION,
    load_compound_box_obstacles,
)


def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Show the Panda box-obstacle signed-distance scene."
    )
    parser.add_argument(
        "--direct",
        action="store_true",
        help="use headless PyBullet DIRECT mode and exit after validation",
    )
    collision_group = parser.add_mutually_exclusive_group()
    collision_group.add_argument(
        "--colliding",
        action="store_true",
        help="show a reproducible configuration that penetrates the workbench",
    )
    collision_group.add_argument(
        "--shelf-collision",
        action="store_true",
        help="show a reproducible configuration that penetrates the cubby shelf",
    )
    return parser.parse_args()


def _draw_closest_segment(
    *,
    position_on_link: tuple[float, float, float],
    position_on_obstacle: tuple[float, float, float],
    distance: float,
    physics_client_id: int,
) -> None:
    """최소거리인 두 표면점을 GUI 선분으로 연결한다."""
    color = (0.9, 0.1, 0.1) if distance < 0.0 else (0.05, 0.05, 0.05)
    pybullet.addUserDebugLine(
        position_on_link,
        position_on_obstacle,
        lineColorRGB=color,
        lineWidth=5.0,
        physicsClientId=physics_client_id,
    )


def main() -> None:
    """기본 자세의 링크별 장애물 거리를 출력하고 장면을 시각화한다."""
    arguments = _parse_arguments()
    physics_client_id = connect_pybullet(gui=not arguments.direct)

    try:
        panda_body_id = load_panda(physics_client_id)
        obstacle_body_ids = load_compound_box_obstacles(physics_client_id)
        if arguments.colliding:
            configuration_name = "workbench collision example"
            joint_angles = PANDA_WORKBENCH_COLLISION_CONFIGURATION
        elif arguments.shelf_collision:
            configuration_name = "cubby shelf collision example"
            joint_angles = PANDA_SHELF_COLLISION_CONFIGURATION
        else:
            configuration_name = "default"
            joint_angles = DEFAULT_PANDA_ARM_CONFIGURATION
        reset_panda_collision_configuration(
            panda_body_id,
            joint_angles,
            physics_client_id,
        )

        distances = pairwise_panda_obstacle_distances(
            panda_body_id,
            obstacle_body_ids,
            physics_client_id,
        )
        closest_point = closest_panda_obstacle_point(
            panda_body_id,
            obstacle_body_ids,
            physics_client_id,
        )

        obstacle_names = tuple(
            obstacle.name for obstacle in DEFAULT_PANDA_COMPOUND_OBSTACLES
        )
        closest_obstacle_index = obstacle_body_ids.index(
            closest_point.obstacle_body_id
        )
        print("Configuration:", configuration_name)
        print("q [rad]:", np.array2string(np.asarray(joint_angles), precision=6))
        print("Obstacle columns:", obstacle_names)
        print("Pairwise signed distances [m]:")
        print(np.array2string(distances, precision=5, suppress_small=True))
        print("Distance matrix shape:", distances.shape)
        print(
            "Minimum pair: "
            f"{closest_point.link_name} -> "
            f"{obstacle_names[closest_obstacle_index]}"
        )
        print(f"f_GT(q) = {closest_point.distance:.6f} m")
        print(
            "Sign convention: "
            "positive=separated, zero=touching, negative=penetrating"
        )

        if arguments.direct:
            return

        _draw_closest_segment(
            position_on_link=closest_point.position_on_link,
            position_on_obstacle=closest_point.position_on_obstacle,
            distance=closest_point.distance,
            physics_client_id=physics_client_id,
        )
        pybullet.configureDebugVisualizer(
            pybullet.COV_ENABLE_GUI,
            0,
            physicsClientId=physics_client_id,
        )
        pybullet.resetDebugVisualizerCamera(
            cameraDistance=1.8,
            cameraYaw=-45.0,
            cameraPitch=-35.0,
            cameraTargetPosition=(0.25, 0.25, 0.38),
            physicsClientId=physics_client_id,
        )
        line_color_name = "빨간" if closest_point.distance < 0.0 else "검은"
        print(
            f"{line_color_name} 선은 Panda와 장애물 사이의 "
            "최소거리 표면점을 연결합니다."
        )
        print("PyBullet GUI를 닫거나 Ctrl-C를 누르면 종료됩니다.")
        while pybullet.isConnected(physics_client_id):
            pybullet.stepSimulation(physicsClientId=physics_client_id)
            time.sleep(1.0 / 240.0)
    except KeyboardInterrupt:
        pass
    finally:
        if pybullet.isConnected(physics_client_id):
            pybullet.disconnect(physicsClientId=physics_client_id)


if __name__ == "__main__":
    main()
