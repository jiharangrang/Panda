"""Panda 팔과 고정 end-effector의 self-collision을 확인한다."""

import argparse
import time

import numpy as np
import pybullet as pybullet

from snu_alcd.collision.panda_ground_truth import closest_panda_collision
from snu_alcd.collision.panda_self_collision import (
    PANDA_SELF_COLLISION_CONFIGURATION,
    closest_panda_self_collision_point,
    pairwise_panda_self_collision_distances,
    panda_self_collision_pairs,
)
from snu_alcd.simulation.panda_model import (
    DEFAULT_PANDA_ARM_CONFIGURATION,
    connect_pybullet,
    load_panda,
    reset_panda_collision_configuration,
)
from snu_alcd.simulation.panda_obstacles import (
    DEFAULT_PANDA_COMPOUND_OBSTACLES,
    load_compound_box_obstacles,
)


def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Show Panda self-collision and combined ground-truth distance."
    )
    parser.add_argument(
        "--direct",
        action="store_true",
        help="use headless PyBullet DIRECT mode and exit after validation",
    )
    parser.add_argument(
        "--colliding",
        action="store_true",
        help="show a reproducible self-collision configuration",
    )
    return parser.parse_args()


def _highlight_self_pair(
    panda_body_id: int,
    *,
    first_link_index: int,
    second_link_index: int,
    distance: float,
    physics_client_id: int,
) -> None:
    """GUI에서 가장 가까운 두 팔 링크를 색으로 강조한다."""
    first_color = (0.90, 0.10, 0.10, 1.0) if distance < 0.0 else (
        0.95,
        0.55,
        0.10,
        1.0,
    )
    second_color = (0.75, 0.05, 0.05, 1.0) if distance < 0.0 else (
        0.95,
        0.80,
        0.10,
        1.0,
    )
    pybullet.changeVisualShape(
        panda_body_id,
        first_link_index,
        rgbaColor=first_color,
        physicsClientId=physics_client_id,
    )
    pybullet.changeVisualShape(
        panda_body_id,
        second_link_index,
        rgbaColor=second_color,
        physicsClientId=physics_client_id,
    )


def main() -> None:
    """기본 또는 충돌 자세의 링크 쌍 거리와 최종 GT를 출력한다."""
    arguments = _parse_arguments()
    physics_client_id = connect_pybullet(gui=not arguments.direct)

    try:
        panda_body_id = load_panda(physics_client_id)
        obstacle_body_ids = load_compound_box_obstacles(physics_client_id)
        joint_angles = (
            PANDA_SELF_COLLISION_CONFIGURATION
            if arguments.colliding
            else DEFAULT_PANDA_ARM_CONFIGURATION
        )
        configuration_name = (
            "self-collision example" if arguments.colliding else "default"
        )
        reset_panda_collision_configuration(
            panda_body_id,
            joint_angles,
            physics_client_id,
        )

        pairs = panda_self_collision_pairs(
            panda_body_id,
            physics_client_id,
        )
        distances = pairwise_panda_self_collision_distances(
            panda_body_id,
            physics_client_id,
        )
        self_point = closest_panda_self_collision_point(
            panda_body_id,
            physics_client_id,
        )
        total_point = closest_panda_collision(
            panda_body_id,
            obstacle_body_ids,
            physics_client_id,
        )

        print("Configuration:", configuration_name)
        print("q [rad]:", np.array2string(np.asarray(joint_angles), precision=6))
        print("Self-collision link pairs:")
        for pair, distance in zip(pairs, distances, strict=True):
            print(
                f"  {pair.first_link_name} <-> {pair.second_link_name}: "
                f"{distance:.6f} m"
            )
        print("Self-distance vector shape:", distances.shape)
        print(
            "Minimum self pair: "
            f"{self_point.pair.first_link_name} <-> "
            f"{self_point.pair.second_link_name}"
        )
        print(f"f_self(q) = {self_point.distance:.6f} m")

        second_entity_name = total_point.second_entity_name
        if total_point.source == "environment":
            if total_point.obstacle_body_id is None:
                raise RuntimeError(
                    "environment collision result is missing obstacle body id"
                )
            obstacle_index = obstacle_body_ids.index(
                total_point.obstacle_body_id
            )
            second_entity_name = DEFAULT_PANDA_COMPOUND_OBSTACLES[
                obstacle_index
            ].name
        print(
            "Overall minimum: "
            f"{total_point.first_link_name} -> {second_entity_name}"
        )
        print("Collision source:", total_point.source)
        print(f"f_GT(q) = {total_point.distance:.6f} m")

        if arguments.direct:
            return

        _highlight_self_pair(
            panda_body_id,
            first_link_index=self_point.pair.first_link_index,
            second_link_index=self_point.pair.second_link_index,
            distance=self_point.distance,
            physics_client_id=physics_client_id,
        )
        line_color = (0.90, 0.05, 0.05) if self_point.distance < 0.0 else (
            0.10,
            0.10,
            0.10,
        )
        pybullet.addUserDebugLine(
            self_point.position_on_first_link,
            self_point.position_on_second_link,
            lineColorRGB=line_color,
            lineWidth=5.0,
            physicsClientId=physics_client_id,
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
        print("강조된 두 링크와 선분이 최소 self-collision 쌍입니다.")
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
