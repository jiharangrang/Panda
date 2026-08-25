"""두 원형 장애물에 대한 2R configuration-space 충돌 지도를 보여준다."""

import matplotlib.pyplot as plt
import numpy as np

from snu_alcd.collision.planar_circle import CircleObstacle
from snu_alcd.configuration_space.planar_2r import (
    compute_obstacle_collision_masks,
)
from snu_alcd.visualization.planar_configuration_space import (
    plot_planar_configuration_space,
)


def main() -> None:
    """1도 간격으로 충돌 여부를 조사하고 장애물별 영역을 그린다."""
    link_lengths = np.array([1.0, 0.8])
    obstacle_a = CircleObstacle(center=(-0.25, -1.0), radius=0.5)
    obstacle_b = CircleObstacle(center=(0.5, 1.0), radius=0.25)
    obstacles = [obstacle_a, obstacle_b]

    joint_angle_degrees = np.arange(0.0, 361.0, 1.0)
    joint_angle_radians = np.deg2rad(joint_angle_degrees)

    collision_masks = compute_obstacle_collision_masks(
        q1_values=joint_angle_radians,
        q2_values=joint_angle_radians,
        link_lengths=link_lengths,
        obstacles=obstacles,
    )

    plot_planar_configuration_space(
        q1_values=joint_angle_radians,
        q2_values=joint_angle_radians,
        collision_masks=collision_masks,
    )
    plt.show()


if __name__ == "__main__":
    main()
