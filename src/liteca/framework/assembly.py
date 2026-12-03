# SPDX-FileCopyrightText: 2026 Mian-Heng Shan
# SPDX-License-Identifier: Apache-2.0
#
# Original method: LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration
# Repository: https://github.com/samynhn/LiteCa

"""Assemble a model binding, cache schedule, and per-branch runtime factory."""

from dataclasses import dataclass, replace

import torch

from liteca.bindings.model import ModelAdapter, PackedScheduleAdapter
from liteca.config import LiteCaConfig
from liteca.core.calibration import TTCCalibrator
from liteca.core.forecast import Forecaster
from liteca.core.precision import ReferenceForecaster
from liteca.core.rank_policy import create_rank_policy
from liteca.core.runtime import LiteCaRuntime
from liteca.schedules import AnchorSchedule, AnchorSteps, CacheSchedule, DynamicSchedule


@dataclass(frozen=True)
class Assembly:
    adapter: ModelAdapter
    config: LiteCaConfig
    schedule: CacheSchedule

    def create_runtime(
        self, rank: int | None = None, *, has_readout: bool = True
    ) -> LiteCaRuntime:
        """Build fresh history and rank selection for a region or its stream."""
        config = self.config
        if rank is not None:
            config = replace(config, gate_rank=rank, stream_ranks=())
        if not has_readout:
            config = replace(
                config, correction="fixed", rank_policy="fixed", auto_rank_mode="mono"
            )
        forecaster = Forecaster(
            method=config.forecast,
            max_order=config.max_order,
            warmup_steps=config.warmup_steps,
            ema_alpha=config.ema_alpha,
        )
        precision = self.adapter.reference_precision
        reference = ReferenceForecaster(forecaster, precision) if precision else None
        return LiteCaRuntime(
            config=config,
            forecaster=reference or forecaster,
            reconstruct=reference.reconstruct if reference else None,
            calibrator=TTCCalibrator(
                bounds=config.coefficient_bounds,
                ridge=config.ridge,
                gram_dtype=torch.float32 if precision == "packed" else torch.float64,
            ),
            rank_policy=create_rank_policy(
                config.rank_policy,
                mode=config.auto_rank_mode,
                tolerance=config.rank_tolerance,
            ),
        )


def assemble(
    adapter: ModelAdapter,
    config: LiteCaConfig,
    *,
    schedule: CacheSchedule | None = None,
) -> Assembly:
    ranks = dict(config.stream_ranks)
    if isinstance(adapter, PackedScheduleAdapter):
        streams = adapter.stream_names
    else:
        streams = (adapter.stream,)
    unknown = ranks.keys() - set(streams)
    if unknown:
        raise ValueError(f"unknown LiteCa stream names: {', '.join(sorted(unknown))}")
    if len(streams) == 1 and ranks:
        config = replace(config, gate_rank=ranks[streams[0]], stream_ranks=())
    if schedule is None:
        schedule = AnchorSchedule(config.warmup_steps, config.refresh_interval)
    return Assembly(adapter=adapter, config=config, schedule=schedule)


def resolve_settings(
    config: LiteCaConfig | None, schedule: CacheSchedule | None
) -> LiteCaConfig:
    settings = LiteCaConfig() if config is None else config
    if not isinstance(settings, LiteCaConfig):
        raise TypeError("config must be LiteCaConfig")
    if schedule is not None and not isinstance(
        schedule, (AnchorSchedule, AnchorSteps, DynamicSchedule)
    ):
        raise TypeError(
            "schedule must be an AnchorSchedule, AnchorSteps or DynamicSchedule"
        )
    return settings
