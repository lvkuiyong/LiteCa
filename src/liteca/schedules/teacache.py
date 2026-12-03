# SPDX-FileCopyrightText: 2026 Mian-Heng Shan
# SPDX-License-Identifier: Apache-2.0
#
# Original method: LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration
# Repository: https://github.com/samynhn/LiteCa

"""TeaCache's FLUX schedule using a calibrated change in modulated block input."""

from collections.abc import Callable, Sequence
from math import isfinite

from torch import Tensor

from liteca.schedules.dynamic import (
    CacheDecision,
    DynamicSchedule,
    SchedulePolicy,
    ScheduleProbe,
    ScheduleStep,
)

_FLUX_COEFFICIENTS = (
    4.98651651e02,
    -2.83781631e02,
    5.58554382e01,
    -3.82021401e00,
    2.64230861e-01,
)


def calibrated_drift_schedule(
    read_input: Callable[[ScheduleStep], Tensor],
    *,
    threshold: float = 0.6,
    coefficients: Sequence[float] = _FLUX_COEFFICIENTS,
    probe: ScheduleProbe = ScheduleProbe("block_input"),
) -> DynamicSchedule:
    """Accumulate calibrated feature drift, using the FLUX defaults."""
    if not isfinite(threshold) or threshold < 0:
        raise ValueError("threshold must be finite and nonnegative")
    coefficients = tuple(coefficients)
    if not coefficients or not all(map(isfinite, coefficients)):
        raise ValueError("calibration requires finite polynomial coefficients")

    def create_policy() -> SchedulePolicy:
        previous = None
        accumulated = 0.0

        def decide(step: ScheduleStep) -> CacheDecision:
            nonlocal previous, accumulated

            current = read_input(step)
            boundary = previous is None or step.step == step.num_steps - 1
            if not boundary:
                # Divide in the model's dtype before evaluating the polynomial.
                relative_change = (
                    (current - previous).abs().mean() / previous.abs().mean()
                ).item()
                estimate = 0.0
                for coefficient in coefficients:
                    estimate = estimate * relative_change + coefficient
                accumulated += estimate

            previous = current.clone()
            if not boundary and accumulated < threshold:
                return CacheDecision.SKIP

            accumulated = 0.0
            return CacheDecision.FULL

        return decide

    return DynamicSchedule(probe, create_policy)
