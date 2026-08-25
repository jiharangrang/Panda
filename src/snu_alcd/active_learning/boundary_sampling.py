"""JointNN의 예측 충돌 경계 근처를 찾는 MCMC sampling."""

import math

import numpy as np
import torch
from numpy.typing import ArrayLike, NDArray
from torch import Tensor, nn


DEFAULT_BOUNDARY_SAMPLE_COUNT = 50
DEFAULT_BOUNDARY_SCALE = 0.1
DEFAULT_PROPOSAL_SCALE = 0.05
DEFAULT_MINIMUM_UNIFORM_VALUE = 0.8
DEFAULT_MAXIMUM_STEPS = 1_000


def _validated_positive_integer(value: int, name: str) -> int:
    """Sampling 개수나 반복 횟수가 양의 정수인지 검사한다."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer")
    if value <= 0:
        raise ValueError(f"{name} must be positive")

    return int(value)


def _validated_positive_scale(value: float, name: str) -> float:
    """분포의 scale 값이 유한한 양수인지 검사한다."""
    validated_value = float(value)
    if not math.isfinite(validated_value) or validated_value <= 0.0:
        raise ValueError(f"{name} must be a positive finite value")

    return validated_value


def _validated_joint_limits(joint_limits: ArrayLike) -> NDArray[np.float64]:
    """자유도별 최솟값과 최댓값을 담은 배열인지 검사한다."""
    limits = np.asarray(joint_limits, dtype=float)

    if limits.ndim != 2 or limits.shape[1] != 2 or limits.shape[0] == 0:
        raise ValueError("joint_limits must have shape (number_of_joints, 2)")
    if not np.all(np.isfinite(limits)):
        raise ValueError("joint_limits must contain only finite values")
    if np.any(limits[:, 0] >= limits[:, 1]):
        raise ValueError("each joint minimum must be smaller than its maximum")

    return limits


def _validated_periodic_joints(
    periodic_joints: ArrayLike | None,
    number_of_joints: int,
) -> NDArray[np.bool_]:
    """각 관절의 주기성 여부를 bool 배열로 변환한다."""
    if periodic_joints is None:
        return np.zeros(number_of_joints, dtype=bool)

    periodic_mask = np.asarray(periodic_joints)
    if periodic_mask.shape != (number_of_joints,):
        raise ValueError(
            "periodic_joints must have shape (number_of_joints,)"
        )
    if not np.issubdtype(periodic_mask.dtype, np.bool_):
        raise TypeError("periodic_joints must contain only boolean values")

    return periodic_mask.astype(bool, copy=False)


def boundary_log_density(
    predicted_distances: Tensor,
    sigma_e: float = DEFAULT_BOUNDARY_SCALE,
) -> Tensor:
    """논문 식 (9)의 log target density를 반환한다.

    입력과 출력 형태는 모두 ``(number_of_samples, 1)``이다. 지수함수를
    직접 계산하지 않고 log density를 사용해 매우 작은 값의 underflow를
    방지한다.
    """
    if not isinstance(predicted_distances, Tensor):
        raise TypeError("predicted_distances must be a torch Tensor")
    if predicted_distances.ndim != 2 or predicted_distances.shape[1] != 1:
        raise ValueError(
            "predicted_distances must have shape (number_of_samples, 1)"
        )
    if predicted_distances.shape[0] == 0:
        raise ValueError("predicted_distances must contain at least one sample")
    if not bool(torch.all(torch.isfinite(predicted_distances))):
        raise ValueError("predicted_distances must contain only finite values")

    boundary_scale = _validated_positive_scale(sigma_e, "sigma_e")
    return -(predicted_distances.square() / boundary_scale**2)


def _predict_boundary_log_density(
    model: nn.Module,
    joint_angles: Tensor,
    sigma_e: float,
) -> tuple[Tensor, Tensor]:
    """모델 예측과 log density를 계산하고 출력 형태를 검사한다."""
    predicted_distances = model(joint_angles)
    expected_shape = (joint_angles.shape[0], 1)
    if predicted_distances.shape != expected_shape:
        raise ValueError(
            "model output must have shape (number_of_samples, 1)"
        )

    finite_predictions = torch.isfinite(predicted_distances)
    log_density = -(predicted_distances.square() / sigma_e**2)
    log_density = torch.where(
        finite_predictions,
        log_density,
        torch.full_like(log_density, -torch.inf),
    )
    return log_density, finite_predictions


def _make_cpu_generator(seed: int | None) -> torch.Generator | None:
    """다른 PyTorch 난수 상태를 바꾸지 않는 CPU generator를 만든다."""
    if seed is None:
        return None

    return torch.Generator(device="cpu").manual_seed(seed)


def sample_boundary_configurations(
    model: nn.Module,
    joint_limits: ArrayLike,
    *,
    number_of_samples: int = DEFAULT_BOUNDARY_SAMPLE_COUNT,
    sigma_e: float = DEFAULT_BOUNDARY_SCALE,
    proposal_scale: float = DEFAULT_PROPOSAL_SCALE,
    minimum_uniform_value: float = DEFAULT_MINIMUM_UNIFORM_VALUE,
    maximum_steps: int = DEFAULT_MAXIMUM_STEPS,
    periodic_joints: ArrayLike | None = None,
    device: str | torch.device = "cpu",
    seed: int | None = 0,
) -> NDArray[np.float32]:
    """벡터화된 MCMC chain으로 예측 경계 근처 관절각을 반환한다.

    반환 형태는 ``(number_of_samples, number_of_joints)``이다. 주기 관절은
    범위 반대편으로 이어 붙이고, 비주기 관절의 범위를 벗어난 proposal은
    거절한다.
    """
    sample_count = _validated_positive_integer(
        number_of_samples,
        "number_of_samples",
    )
    step_count = _validated_positive_integer(maximum_steps, "maximum_steps")
    boundary_scale = _validated_positive_scale(sigma_e, "sigma_e")
    random_walk_scale = _validated_positive_scale(
        proposal_scale,
        "proposal_scale",
    )
    validated_minimum_uniform_value = float(minimum_uniform_value)
    if (
        not math.isfinite(validated_minimum_uniform_value)
        or not 0.0 <= validated_minimum_uniform_value < 1.0
    ):
        raise ValueError("minimum_uniform_value must be in the range [0, 1)")

    limits = _validated_joint_limits(joint_limits)
    number_of_joints = limits.shape[0]
    periodic_mask = _validated_periodic_joints(
        periodic_joints,
        number_of_joints,
    )
    sampling_device = torch.device(device)
    random_generator = _make_cpu_generator(seed)

    lower_limits_cpu = torch.as_tensor(limits[:, 0], dtype=torch.float32)
    upper_limits_cpu = torch.as_tensor(limits[:, 1], dtype=torch.float32)
    joint_widths_cpu = upper_limits_cpu - lower_limits_cpu
    initial_unit_samples = torch.rand(
        (sample_count, number_of_joints),
        generator=random_generator,
        dtype=torch.float32,
    )
    current_joint_angles = (
        lower_limits_cpu + initial_unit_samples * joint_widths_cpu
    ).to(sampling_device)

    lower_limits = lower_limits_cpu.to(sampling_device)
    upper_limits = upper_limits_cpu.to(sampling_device)
    joint_widths = joint_widths_cpu.to(sampling_device)
    periodic_mask_tensor = torch.as_tensor(
        periodic_mask,
        dtype=torch.bool,
        device=sampling_device,
    )

    was_training = model.training
    model.to(sampling_device)
    model.eval()

    with torch.no_grad():
        current_log_density, current_is_finite = _predict_boundary_log_density(
            model,
            current_joint_angles,
            boundary_scale,
        )
        if not bool(torch.all(current_is_finite)):
            raise ValueError("model must return finite distances for initial samples")

        for _ in range(step_count):
            proposal_noise = torch.randn(
                (sample_count, number_of_joints),
                generator=random_generator,
                dtype=torch.float32,
            ).to(sampling_device)
            proposed_joint_angles = (
                current_joint_angles + random_walk_scale * proposal_noise
            )

            wrapped_joint_angles = lower_limits + torch.remainder(
                proposed_joint_angles - lower_limits,
                joint_widths,
            )
            proposed_joint_angles = torch.where(
                periodic_mask_tensor,
                wrapped_joint_angles,
                proposed_joint_angles,
            )
            inside_nonperiodic_limits = torch.all(
                periodic_mask_tensor
                | (
                    (proposed_joint_angles >= lower_limits)
                    & (proposed_joint_angles <= upper_limits)
                ),
                dim=1,
                keepdim=True,
            )

            safe_proposed_joint_angles = torch.where(
                inside_nonperiodic_limits,
                proposed_joint_angles,
                current_joint_angles,
            )
            proposed_log_density, proposed_is_finite = (
                _predict_boundary_log_density(
                    model,
                    safe_proposed_joint_angles,
                    boundary_scale,
                )
            )
            uniform_random_values = (
                validated_minimum_uniform_value
                + (1.0 - validated_minimum_uniform_value)
                * torch.rand(
                    (sample_count, 1),
                    generator=random_generator,
                    dtype=torch.float32,
                ).to(sampling_device)
            )
            log_acceptance_ratio = proposed_log_density - current_log_density
            accepted = (
                inside_nonperiodic_limits
                & proposed_is_finite
                & (log_acceptance_ratio > torch.log(uniform_random_values))
            )

            current_joint_angles = torch.where(
                accepted,
                safe_proposed_joint_angles,
                current_joint_angles,
            )
            current_log_density = torch.where(
                accepted,
                proposed_log_density,
                current_log_density,
            )

    if was_training:
        model.train()

    return current_joint_angles.cpu().numpy()
