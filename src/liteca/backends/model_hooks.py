# SPDX-FileCopyrightText: 2026 Mian-Heng Shan
# SPDX-License-Identifier: Apache-2.0
#
# Original method: LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration
# Repository: https://github.com/samynhn/LiteCa

"""Install reversible, instance-local model hooks for a denoising region."""

from collections.abc import Callable
from functools import partial

from torch import nn

from liteca.framework.denoising import DenoisingRegion

PATCH_ATTRIBUTE = "_liteca_patch"
_MISSING = object()

WrapForward = Callable[[Callable], Callable]
RegisterForward = Callable[[nn.Module, WrapForward], Callable[[], None]]


def replace_instance(instance: object, name: str, value: object) -> Callable[[], None]:
    previous = vars(instance).get(name, _MISSING)
    setattr(instance, name, value)

    def restore() -> None:
        if vars(instance).get(name) is value:
            if previous is _MISSING:
                delattr(instance, name)
            else:
                setattr(instance, name, previous)

    return restore


def _register_instance_forward(
    module: nn.Module, wrap: WrapForward
) -> Callable[[], None]:
    return replace_instance(module, "forward", wrap(getattr(module, "forward")))


def bind_model(
    region: DenoisingRegion,
    step_index: Callable[[], int],
    cleanup: list[Callable[[], None]],
    *,
    register_forward: RegisterForward | None = None,
) -> None:
    adapter = region.adapter
    if hasattr(adapter.model, PATCH_ATTRIBUTE):
        raise RuntimeError("a LiteCa patch is already installed")
    register = register_forward or _register_instance_forward
    cleanup.append(replace_instance(adapter.model, PATCH_ATTRIBUTE, region))
    cleanup.append(
        register(
            adapter.model,
            lambda original: region.wrap_denoiser_forward(original, step_index),
        )
    )
    for index, block in enumerate(adapter.blocks):
        cleanup.append(register(block.module, partial(region.block, index, block)))
    for gate in adapter.base_gates:
        cleanup.append(gate.module.register_forward_hook(region.gate(gate)).remove)
    if region.config.gate_rank or adapter.base_gates:
        for index, tap in enumerate(adapter.features):
            cleanup.append(
                tap.module.register_forward_hook(region.feature(index, tap)).remove
            )
