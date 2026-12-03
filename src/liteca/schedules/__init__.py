# SPDX-FileCopyrightText: 2026 Mian-Heng Shan
# SPDX-License-Identifier: Apache-2.0
#
# Original method: LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration
# Repository: https://github.com/samynhn/LiteCa

"""Cache scheduling policies and their public contracts."""

from liteca.schedules.dynamic import (
    CacheDecision,
    DynamicSchedule,
    SchedulePolicy,
    ScheduleProbe,
    ScheduleStep,
)
from liteca.schedules.fixed import AnchorSchedule
from liteca.schedules.manual import AnchorSteps

CacheSchedule = AnchorSchedule | AnchorSteps | DynamicSchedule

__all__ = [
    "AnchorSchedule",
    "AnchorSteps",
    "CacheDecision",
    "CacheSchedule",
    "DynamicSchedule",
    "SchedulePolicy",
    "ScheduleProbe",
    "ScheduleStep",
]
