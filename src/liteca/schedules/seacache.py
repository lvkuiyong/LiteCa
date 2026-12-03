# SPDX-FileCopyrightText: 2026 Mian-Heng Shan
# SPDX-License-Identifier: Apache-2.0
#
# Original method: LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration
# Repository: https://github.com/samynhn/LiteCa

"""SeaCache's spatial flow filter and accumulated input drift."""

from collections.abc import Callable
from math import isfinite

import torch
from torch import Tensor

from liteca.schedules.dynamic import (
    CacheDecision,
    DynamicSchedule,
    SchedulePolicy,
    ScheduleProbe,
    ScheduleStep,
)


def _filter(feature: Tensor, grid: tuple[int, int], sigma: float) -> Tensor:
    values = feature.reshape(feature.shape[0], *grid, feature.shape[-1]).float()
    sigma = max(1e-6, min(1 - 1e-6, sigma))
    signal = 1 - sigma
    responses = []
    for axis in (-2, -3):
        frequency = torch.fft.fftfreq(
            values.shape[axis], device=values.device, dtype=values.dtype
        )
        power = 1 / (frequency.abs().square() + 1e-16)
        response = (signal * power) / (signal**2 * power + sigma**2 + 1e-16)
        shape = [1] * values.ndim
        shape[axis] = -1
        responses.append(response.reshape(shape))

    kernel = responses[0] * responses[1]
    kernel = kernel / kernel.mean()
    spectrum = torch.fft.fftn(values, dim=(-2, -3))
    return (
        torch.fft.ifftn(spectrum * kernel, dim=(-2, -3))
        .real.reshape_as(feature)
        .to(feature.dtype)
    )


def spectral_drift_schedule(
    read_input: Callable[[ScheduleStep], Tensor],
    *,
    spatial_shape: tuple[int, int],
    threshold: float = 0.4,
) -> DynamicSchedule:
    """Accumulate filtered relative L1 in a two-dimensional token grid."""
    if not isfinite(threshold) or threshold <= 0:
        raise ValueError("threshold must be finite and positive")
    if len(spatial_shape) != 2 or any(
        type(size) is not int or size < 1 for size in spatial_shape
    ):
        raise ValueError("spatial_shape must contain two positive integers")

    def create_policy() -> SchedulePolicy:
        previous = None
        distance = 0.0

        def decide(step: ScheduleStep) -> CacheDecision:
            nonlocal previous, distance

            feature = read_input(step)
            last = step.step == step.num_steps - 1
            if previous is not None and not last:
                if step.sigma is None:
                    raise ValueError("the spectral schedule requires scheduler sigmas")
                feature = _filter(feature, spatial_shape, step.sigma.item())
                distance += float(
                    (feature - previous).abs().mean() / (previous.abs().mean() + 1e-16)
                )
            full = previous is None or last or distance >= threshold
            if full:
                distance = 0.0
            previous = feature.clone()
            return CacheDecision.FULL if full else CacheDecision.SKIP

        return decide

    return DynamicSchedule(ScheduleProbe("block_input"), create_policy)
