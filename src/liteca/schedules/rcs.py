# SPDX-FileCopyrightText: 2026 Mian-Heng Shan
# SPDX-License-Identifier: Apache-2.0
#
# Original method: LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration
# Repository: https://github.com/samynhn/LiteCa

"""First-module RCS schedule from equations 19–22, using first-order Taylor."""

from collections.abc import Callable
from math import isfinite

from torch import Tensor

from liteca.schedules.dynamic import (
    CacheDecision,
    DynamicSchedule,
    SchedulePolicy,
    ScheduleProbe,
    ScheduleStep,
)


def input_prediction_schedule(
    read_input: Callable[[ScheduleStep], Tensor],
    *,
    threshold: float,
) -> DynamicSchedule:
    """Accumulate the first module's relative input prediction error."""
    if not isfinite(threshold) or threshold <= 0:
        raise ValueError("threshold must be finite and positive")

    def create_policy() -> SchedulePolicy:
        anchor_input = None
        derivative = None
        anchor_step = None
        accumulated = 0.0

        def decide(step: ScheduleStep) -> CacheDecision:
            nonlocal anchor_input, derivative, anchor_step, accumulated

            current = read_input(step).float()
            if derivative is not None:
                prediction = anchor_input + derivative * (step.step - anchor_step)
                scale = current.abs().mean().clamp_min(1e-12)
                accumulated += ((current - prediction).abs().mean() / scale).item()
                if accumulated <= threshold:
                    return CacheDecision.SKIP

            # Collect two full steps before a first-order prediction is available.
            if anchor_input is not None:
                derivative = (current - anchor_input) / (step.step - anchor_step)
            anchor_input = current.clone()
            anchor_step = step.step
            accumulated = 0.0
            return CacheDecision.FULL

        return decide

    return DynamicSchedule(ScheduleProbe("block_input"), create_policy)
