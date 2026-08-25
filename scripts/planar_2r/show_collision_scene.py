"""지정한 2R 자세와 원형 장애물의 충돌거리 장면을 보여준다."""

import matplotlib.pyplot as plt
import numpy as np

from snu_alcd.collision.planar_circle import (
    CircleObstacle,
    minimum_collision_distance,
    pairwise_collision_distances,
)
from snu_alcd.kinematics.planar_2r import forward_kinematics
from snu_alcd.visualization.planar_collision import plot_planar_collision_scene


def main() -> None:
    """현재 예제 자세의 충돌거리를 계산하고 정적 장면으로 그린다."""
    link_lengths = np.array([1.0, 0.8])
    joint_angles_degrees = np.array([30.0, 60.0])
    obstacle_a = CircleObstacle(center=(-0.25, -1.0), radius=0.5)
    obstacle_b = CircleObstacle(center=(0.5, 1.0), radius=0.25)
    obstacles = [obstacle_a, obstacle_b]

    joint_positions = forward_kinematics(
        joint_angles=np.deg2rad(joint_angles_degrees),
        link_lengths=link_lengths,
    )
    distances = pairwise_collision_distances(
        joint_positions=joint_positions,
        obstacles=obstacles,
    )
    minimum_distance = minimum_collision_distance(
        joint_positions=joint_positions,
        obstacles=obstacles,
    )

    print("pairwise signed distances (rows=links, columns=obstacles):")
    print(distances)
    print(f"minimum signed distance: {minimum_distance:+.8f}")

    plot_planar_collision_scene(
        joint_positions=joint_positions,
        obstacles=obstacles,
    )
    plt.show()


if __name__ == "__main__":
    main()
