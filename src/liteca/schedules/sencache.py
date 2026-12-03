# SPDX-FileCopyrightText: 2026 Mian-Heng Shan
# SPDX-License-Identifier: Apache-2.0
#
# Original method: LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration
# Repository: https://github.com/samynhn/LiteCa

"""Wan 2.1 SenCache schedule using the authors' sensitivity profile."""

from collections.abc import Callable
from math import isfinite
from pathlib import Path

from torch import Tensor

from liteca.schedules.dynamic import (
    CacheDecision,
    DynamicSchedule,
    SchedulePolicy,
    ScheduleProbe,
    ScheduleStep,
)


def sensitivity_schedule(
    profile: str | Path,
    *,
    start_threshold: float = 0.005,
    main_threshold: float = 0.07,
    max_consecutive_skips: int = 10,
    threshold_scale: float = 1447.97790038,
    read_latent: Callable[[ScheduleStep], Tensor] | None = None,
) -> DynamicSchedule:
    """Apply the official dual-threshold rule to the conditional Wan trajectory.

    For exact upstream precision, read_latent should return WanPipeline's
    FP32 scheduler latent before its cast to transformer dtype. The default
    threshold scale is the official value for 832x480 and 81 frames.
    """
    if any(
        not isfinite(value) or value <= 0
        for value in (start_threshold, main_threshold, threshold_scale)
    ):
        raise ValueError("thresholds must be finite and positive")
    if type(max_consecutive_skips) is not int or max_consecutive_skips < 1:
        raise ValueError("max_consecutive_skips must be a positive integer")

    import numpy as np

    with np.load(profile, allow_pickle=False) as archive:
        timesteps = archive["timesteps"]
        latent_norms = archive["J_x_norm"]
        timestep_norms = archive["J_t_norm"]
    if (
        timesteps.ndim != 1
        or timesteps.size == 0
        or latent_norms.shape != timesteps.shape
        or timestep_norms.shape != timesteps.shape
        or not all(
            np.isfinite(values).all()
            for values in (timesteps, latent_norms, timestep_norms)
        )
        or (latent_norms < 0).any()
        or (timestep_norms < 0).any()
    ):
        raise ValueError("invalid Wan sensitivity profile")
    latent_norms = latent_norms.tolist()
    timestep_norms = timestep_norms.tolist()

    def create_policy() -> SchedulePolicy:
        anchor_latent = None
        anchor_timestep = None
        latent_sensitivity = 0.0
        timestep_sensitivity = 0.0
        consecutive_skips = 0

        def decide(step: ScheduleStep) -> CacheDecision:
            nonlocal anchor_latent, anchor_timestep, consecutive_skips
            nonlocal latent_sensitivity, timestep_sensitivity

            latent = step.latent if read_latent is None else read_latent(step)
            timestep = step.timestep.item()
            # Official Wan counts two forward calls for each denoising step.
            early = 2 * step.step < round(2 * step.num_steps * 0.2)
            threshold = start_threshold if early else main_threshold
            threshold *= threshold_scale
            if anchor_latent is not None:
                latent_drift = (latent - anchor_latent).norm().item()
                timestep_drift = abs(timestep - anchor_timestep)
                error = (
                    latent_sensitivity * latent_drift
                    + timestep_sensitivity * timestep_drift
                )
                if error < threshold and consecutive_skips < max_consecutive_skips:
                    consecutive_skips += 1
                    return CacheDecision.SKIP

            index = np.abs(timesteps - timestep).argmin()
            latent_sensitivity = latent_norms[index]
            timestep_sensitivity = timestep_norms[index]
            anchor_latent = latent.clone()
            anchor_timestep = timestep
            consecutive_skips = 0
            return CacheDecision.FULL

        return decide

    return DynamicSchedule(ScheduleProbe("latent"), create_policy)
