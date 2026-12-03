# SPDX-FileCopyrightText: 2026 Mian-Heng Shan
# SPDX-License-Identifier: Apache-2.0
#
# Original method: LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration
# Repository: https://github.com/samynhn/LiteCa

"""First-order CGTaylor confidence rule for the FLUX block output probe."""

from math import isfinite

from liteca.schedules.dynamic import (
    CacheDecision,
    DynamicSchedule,
    SchedulePolicy,
    ScheduleProbe,
    ScheduleStep,
)


def block_prediction_schedule(*, threshold: float = 0.03) -> DynamicSchedule:
    """Refresh once the first-block Taylor prediction error reaches threshold."""
    if not isfinite(threshold) or threshold <= 0:
        raise ValueError("threshold must be finite and positive")

    def create_policy() -> SchedulePolicy:
        latest = None
        derivative = None
        last_refresh = 0

        def decide(step: ScheduleStep) -> CacheDecision:
            nonlocal latest, derivative, last_refresh

            if step.step < 5:
                return CacheDecision.FULL

            current = step.feature
            predicted = 0 if latest is None else latest
            if derivative is not None:
                predicted = predicted + derivative * (step.step - last_refresh)
            error = (
                (predicted - current).abs().mean()
                / current.abs().mean().clamp_min(1e-12)
            ).item()
            if error >= threshold:
                if latest is not None:
                    derivative = (current - latest) / (step.step - last_refresh)
                latest, last_refresh = current.clone(), step.step
                return CacheDecision.FULL
            if step.step == step.num_steps - 1:
                return CacheDecision.FULL
            return CacheDecision.SKIP

        return decide

    return DynamicSchedule(ScheduleProbe("block_output"), create_policy)
