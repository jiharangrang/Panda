"""값을 쉽게 바꿔 실행하는 2R 순기구학 예제."""

import matplotlib.pyplot as plt
import numpy as np

from snu_alcd.kinematics.planar_2r import forward_kinematics
from snu_alcd.visualization.planar_2r import plot_planar_2r


def main() -> None:
    """한 자세의 좌표를 계산하고 출력한 뒤 그림으로 보여준다."""
    link_lengths = np.array([1.0, 0.8])
    joint_angles_degrees = np.array([30.0, 60.0])
    joint_angles_radians = np.deg2rad(joint_angles_degrees)

    joint_positions = forward_kinematics(
        joint_angles=joint_angles_radians,
        link_lengths=link_lengths,
    )

    print(f"link lengths: {link_lengths}")
    print(f"joint angles (degrees): {joint_angles_degrees}")
    for point_name, position in zip(
        ("base p0", "elbow p1", "end effector p2"),
        joint_positions,
    ):
        print(f"{point_name}: {position}")

    plot_planar_2r(joint_positions)
    plt.show()


if __name__ == "__main__":
    main()
