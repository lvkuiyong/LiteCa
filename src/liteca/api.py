# SPDX-FileCopyrightText: 2026 Mian-Heng Shan
# SPDX-License-Identifier: Apache-2.0
#
# Original method: LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration
# Repository: https://github.com/samynhn/LiteCa

"""Public installation entries."""

from liteca.backends.comfyui import clone_with_cache
from liteca.backends.diffusers import install
from liteca.backends.diffusers_registry import adapter_for
from liteca.config import LiteCaConfig
from liteca.framework.assembly import assemble, resolve_settings
from liteca.handle import PatchHandle
from liteca.schedules import CacheSchedule


def apply_patch(
    pipeline: object,
    config: LiteCaConfig | None = None,
    *,
    schedule: CacheSchedule | None = None,
) -> PatchHandle:
    """Install LiteCa with the default fixed, explicit, or dynamic schedule.

    The patch API was inspired by ToMe (Token Merging: Your ViT but Faster).
    Their work is what first got me interested in making models more efficient.

    https://github.com/facebookresearch/tome
    """
    settings = resolve_settings(config, schedule)
    components = assemble(adapter_for(pipeline), settings, schedule=schedule)
    return install(pipeline, components)


def apply_comfyui_patch(
    model: object,
    config: LiteCaConfig | None = None,
    *,
    schedule: CacheSchedule | None = None,
) -> object:
    """Clone a native ComfyUI FLUX.1 MODEL and configure LiteCa for Euler."""
    return clone_with_cache(
        model, resolve_settings(config, schedule), schedule=schedule
    )


def remove_patch(handle: PatchHandle) -> None:
    handle.close()
