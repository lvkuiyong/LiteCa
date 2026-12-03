# SPDX-FileCopyrightText: 2026 Mian-Heng Shan
# SPDX-License-Identifier: Apache-2.0
#
# Original method: LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration
# Repository: https://github.com/samynhn/LiteCa

"""Probe observations and per-generation policy factories."""

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Literal

from torch import Tensor


class CacheDecision(Enum):
    FULL = "full"
    SKIP = "skip"


@dataclass(frozen=True)
class ScheduleProbe:
    """Where to observe a tensor when deciding whether to refresh the cache."""

    source: Literal["latent", "block_input", "block_output"]
    block_index: int = 0

    def __post_init__(self) -> None:
        if self.source not in ("latent", "block_input", "block_output"):
            raise ValueError(f"unknown schedule probe: {self.source!r}")
        if type(self.block_index) is not int or self.block_index < 0:
            raise ValueError("schedule probe block index must be nonnegative")
        if self.source == "latent" and self.block_index != 0:
            raise ValueError("latent probes do not select a block")


@dataclass(frozen=True)
class ScheduleStep:
    """Read-only observations for one denoising step's cache decision."""

    step: int
    num_steps: int
    timestep: Tensor
    sigma: Tensor | None
    last_anchor: int | None
    latent: Tensor
    feature: Tensor
    region_input: Tensor | None
    embedding: Tensor | None


SchedulePolicy = Callable[[ScheduleStep], CacheDecision]


@dataclass(frozen=True)
class DynamicSchedule:
    """Configure a probe and create a fresh decision policy per generation."""

    probe: ScheduleProbe
    create_policy: Callable[[], SchedulePolicy]

    def __post_init__(self) -> None:
        if not isinstance(self.probe, ScheduleProbe):
            raise TypeError("probe must be a ScheduleProbe")
        if not callable(self.create_policy):
            raise TypeError("create_policy must be callable")
