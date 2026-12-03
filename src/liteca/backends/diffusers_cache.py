# SPDX-FileCopyrightText: 2026 Mian-Heng Shan
# SPDX-License-Identifier: Apache-2.0
#
# Original method: LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration
# Repository: https://github.com/samynhn/LiteCa

"""Adapter for Diffusers CacheMixin and its HookRegistry."""

from collections.abc import Callable

from torch import nn

from liteca.backends.diffusers import install_transformer
from liteca.backends.model_hooks import PATCH_ATTRIBUTE, WrapForward
from liteca.bindings.model import Scheduler
from liteca.config import LiteCaConfig
from liteca.errors import IntegrationNotImplementedError
from liteca.framework.assembly import assemble, resolve_settings
from liteca.handle import PatchHandle
from liteca.models.flux.adapter import FluxAdapter
from liteca.schedules import CacheSchedule


def _register_forward(module: nn.Module, wrap: WrapForward) -> Callable[[], None]:
    from diffusers.hooks import HookRegistry, ModelHook

    class RegionForwardHook(ModelHook):
        def initialize_hook(self, module: nn.Module) -> nn.Module:
            self.region = getattr(module, PATCH_ATTRIBUTE, None)
            self._is_stateful = self.region is not None
            self.delegate = getattr(module, "forward")
            self.wrapped = wrap(self.delegate)
            return module

        def reset_state(self, module: nn.Module) -> None:
            if self.region is not None:
                with self.region.lock:
                    self.region.reset()

        def new_forward(self, module: nn.Module, *args, **kwargs):
            delegate = self.fn_ref.original_forward
            if self.delegate is not delegate:
                self.wrapped = wrap(delegate)
                self.delegate = delegate
            return self.wrapped(*args, **kwargs)

    registry = HookRegistry.check_if_exists_or_initialize(module)
    name = "liteca_region"
    registry.register_hook(RegionForwardHook(), name)
    return lambda: registry.remove_hook(name, recurse=False)


def install_liteca_cache(
    model: nn.Module,
    scheduler: Scheduler,
    config: LiteCaConfig | None = None,
    *,
    schedule: CacheSchedule | None = None,
) -> PatchHandle:
    """Install the FLUX.1 implementation via the native Diffusers registry."""
    from diffusers import FlowMatchEulerDiscreteScheduler, FluxTransformer2DModel

    if (
        type(model) is not FluxTransformer2DModel
        or type(scheduler) is not FlowMatchEulerDiscreteScheduler
    ):
        raise IntegrationNotImplementedError(
            "LiteCa CacheMixin integration requires FLUX.1 and FlowMatch Euler"
        )
    settings = resolve_settings(config, schedule)
    assembly = assemble(FluxAdapter(model), settings, schedule=schedule)
    return install_transformer(scheduler, assembly, register_forward=_register_forward)
