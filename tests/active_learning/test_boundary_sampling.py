"""충돌 경계 target density와 MCMC sampling 테스트."""

import numpy as np
import pytest
import torch
from torch import Tensor, nn

from snu_alcd.active_learning.boundary_sampling import (
    DEFAULT_BOUNDARY_SAMPLE_COUNT,
    boundary_log_density,
    sample_boundary_configurations,
)


class VerticalBoundaryModel(nn.Module):
    """첫 번째 관절각이 pi일 때 거리가 0인 간단한 예측 모델."""

    def forward(self, joint_angles: Tensor) -> Tensor:
        return joint_angles[:, :1] - torch.pi


def test_boundary_log_density_matches_equation_nine() -> None:
    """Log density는 거리 제곱을 sigma_e 제곱으로 나눈 음수이다."""
    predicted_distances = torch.tensor([[0.0], [0.1], [-0.2]])

    log_density = boundary_log_density(predicted_distances, sigma_e=0.1)

    torch.testing.assert_close(
        log_density,
        torch.tensor([[0.0], [-1.0], [-4.0]]),
    )


def test_default_sample_count_concentrates_near_predicted_boundary() -> None:
    """기본 50개 chain의 마지막 위치가 예측 경계 근처에 모인다."""
    model = VerticalBoundaryModel()
    model.train()

    samples = sample_boundary_configurations(
        model=model,
        joint_limits=((0.0, 2.0 * np.pi), (0.0, 2.0 * np.pi)),
        sigma_e=0.1,
        proposal_scale=0.2,
        minimum_uniform_value=0.8,
        maximum_steps=300,
        periodic_joints=(True, True),
        seed=7,
    )

    assert samples.shape == (DEFAULT_BOUNDARY_SAMPLE_COUNT, 2)
    assert np.all(samples >= 0.0)
    assert np.all(samples < 2.0 * np.pi)
    assert np.mean(np.abs(samples[:, 0] - np.pi)) < 0.08
    assert model.training


def test_sampling_is_reproducible_with_the_same_seed() -> None:
    """같은 seed와 설정은 같은 경계 표본을 만든다."""
    keyword_arguments = {
        "model": VerticalBoundaryModel(),
        "joint_limits": ((0.0, 2.0 * np.pi), (0.0, 2.0 * np.pi)),
        "number_of_samples": 8,
        "maximum_steps": 20,
        "periodic_joints": (True, True),
        "seed": 11,
    }

    first_samples = sample_boundary_configurations(**keyword_arguments)
    second_samples = sample_boundary_configurations(**keyword_arguments)

    np.testing.assert_array_equal(first_samples, second_samples)


def test_nonperiodic_proposals_remain_inside_joint_limits() -> None:
    """제한 관절에서는 범위를 벗어난 proposal이 결과에 포함되지 않는다."""
    samples = sample_boundary_configurations(
        model=VerticalBoundaryModel(),
        joint_limits=((0.0, 2.0 * np.pi), (0.0, 1.0)),
        number_of_samples=20,
        proposal_scale=3.0,
        maximum_steps=50,
        periodic_joints=(True, False),
        seed=13,
    )

    assert np.all(samples[:, 0] >= 0.0)
    assert np.all(samples[:, 0] < 2.0 * np.pi)
    assert np.all(samples[:, 1] >= 0.0)
    assert np.all(samples[:, 1] <= 1.0)


@pytest.mark.parametrize(
    ("keyword_arguments", "message"),
    [
        ({"number_of_samples": 0}, "number_of_samples must be positive"),
        ({"sigma_e": 0.0}, "sigma_e must be a positive finite value"),
        (
            {"minimum_uniform_value": 1.0},
            "minimum_uniform_value must be in the range",
        ),
        (
            {"periodic_joints": (True,)},
            "periodic_joints must have shape",
        ),
    ],
)
def test_invalid_sampling_settings_are_rejected(
    keyword_arguments: dict[str, object],
    message: str,
) -> None:
    """잘못된 MCMC 설정은 sampling 전에 명확한 오류를 낸다."""
    with pytest.raises((TypeError, ValueError), match=message):
        sample_boundary_configurations(
            model=VerticalBoundaryModel(),
            joint_limits=((0.0, 2.0 * np.pi), (0.0, 2.0 * np.pi)),
            maximum_steps=1,
            **keyword_arguments,
        )
