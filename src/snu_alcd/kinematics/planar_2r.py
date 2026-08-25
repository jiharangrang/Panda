"""평면 2R 로봇의 순기구학 계산."""

import numpy as np
from numpy.typing import ArrayLike, NDArray


def forward_kinematics(
    joint_angles: ArrayLike,
    link_lengths: ArrayLike,
) -> NDArray[np.float64]:
    """관절각과 링크 길이로 베이스, 팔꿈치, 말단 좌표를 계산한다."""
    angles = np.asarray(joint_angles, dtype=float)
    lengths = np.asarray(link_lengths, dtype=float)

    if angles.shape != (2,):
        raise ValueError("joint_angles must contain exactly two values: [q1, q2]")
    if lengths.shape != (2,):
        raise ValueError("link_lengths must contain exactly two values: [l1, l2]")
    if not np.all(np.isfinite(angles)):
        raise ValueError("joint_angles must contain only finite values")
    if not np.all(np.isfinite(lengths)):
        raise ValueError("link_lengths must contain only finite values")
    if np.any(lengths <= 0.0):
        raise ValueError("link_lengths must be positive")

    q1, q2 = angles
    l1, l2 = lengths

    base = np.array([0.0, 0.0])
    elbow = l1 * np.array([np.cos(q1), np.sin(q1)])
    end_effector = elbow + l2 * np.array(
        [np.cos(q1 + q2), np.sin(q1 + q2)]
    )

    return np.vstack((base, elbow, end_effector))
