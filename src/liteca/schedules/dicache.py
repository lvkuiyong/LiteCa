# SPDX-FileCopyrightText: 2026 Mian-Heng Shan
# SPDX-License-Identifier: Apache-2.0
#
# Original method: LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration
# Repository: https://github.com/samynhn/LiteCa

"""DiCache's FLUX schedule using a LiteCa block output probe."""

from math import isfinite
from typing import Literal

from liteca.schedules.dynamic import (
    CacheDecision,
    DynamicSchedule,
    SchedulePolicy,
    ScheduleProbe,
    ScheduleStep,
)


def probe_drift_schedule(
    *,
    probe_depth: int = 1,
    error: Literal["delta_y", "delta_minus"] = "delta_y",
    threshold: float | None = None,
    retention_ratio: float | None = None,
) -> DynamicSchedule:
    """Accumulate adjacent shallow-feature drift with the official FLUX defaults."""
    if error not in ("delta_y", "delta_minus"):
        raise ValueError("error must be delta_y or delta_minus")
    if type(probe_depth) is not int or probe_depth < 1:
        raise ValueError("probe_depth must be a positive integer")
    if threshold is None:
        threshold = 0.4 if error == "delta_y" else 0.08
    if retention_ratio is None:
        retention_ratio = 0.2 if error == "delta_y" else 0.0
    if not isfinite(threshold) or threshold <= 0:
        raise ValueError("threshold must be finite and positive")
    if not 0 <= retention_ratio <= 1:
        raise ValueError("retention_ratio must be between 0 and 1")

    def create_policy() -> SchedulePolicy:
        previous_output = None
        previous_input = None
        accumulated = 0

        def decide(step: ScheduleStep) -> CacheDecision:
            nonlocal previous_input, previous_output, accumulated

            if error == "delta_minus" and step.region_input is None:
                raise ValueError("delta_minus requires a region input")

            force_full = (
                step.step <= int(retention_ratio * step.num_steps)
                or step.step == step.num_steps - 1
            )
            if not force_full:
                output_change = (
                    step.feature - previous_output
                ).abs().mean() / previous_output.abs().mean()
                if error == "delta_minus":
                    input_change = (
                        step.region_input - previous_input
                    ).abs().mean() / previous_input.abs().mean()
                    output_change = (output_change - input_change).abs()
                # Match upstream tensor accumulation, including BF16 rounding.
                accumulated += output_change

            previous_output = step.feature.clone()
            if error == "delta_minus":
                previous_input = step.region_input.clone()
            if not force_full and accumulated < threshold:
                return CacheDecision.SKIP
            accumulated = 0
            return CacheDecision.FULL

        return decide

    probe = ScheduleProbe("block_output", block_index=probe_depth - 1)
    return DynamicSchedule(probe, create_policy)
