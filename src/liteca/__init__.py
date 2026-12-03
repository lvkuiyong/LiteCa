# SPDX-FileCopyrightText: 2026 Mian-Heng Shan
# SPDX-License-Identifier: Apache-2.0
#
# Original method: LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration
# Repository: https://github.com/samynhn/LiteCa

"""Small public API."""

from liteca.api import apply_comfyui_patch, apply_patch, remove_patch
from liteca.config import LiteCaConfig, load_model_config, load_preset
from liteca.handle import PatchHandle
from liteca.schedules import (
    AnchorSchedule,
    AnchorSteps,
    CacheDecision,
    DynamicSchedule,
    ScheduleProbe,
    ScheduleStep,
)

__all__ = [
    "AnchorSchedule",
    "AnchorSteps",
    "CacheDecision",
    "DynamicSchedule",
    "LiteCaConfig",
    "PatchHandle",
    "ScheduleProbe",
    "ScheduleStep",
    "apply_comfyui_patch",
    "apply_patch",
    "load_model_config",
    "load_preset",
    "remove_patch",
]
