# SPDX-FileCopyrightText: 2026 Mian-Heng Shan
# SPDX-License-Identifier: Apache-2.0
#
# Original method: LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration
# Repository: https://github.com/samynhn/LiteCa

"""Install LiteCa on a ComfyUI FLUX MODEL using the native Euler sampler."""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

from liteca.backends.model_hooks import bind_model
from liteca.config import LiteCaConfig
from liteca.errors import IntegrationNotImplementedError
from liteca.framework.assembly import Assembly, assemble
from liteca.framework.denoising import DenoisingRegion
from liteca.models.flux.comfy import ComfyFluxAdapter
from liteca.schedules import CacheSchedule


@dataclass(frozen=True)
class _EulerWrapper:
    assembly: Assembly
    model_sampling: object
    euler: Callable

    def __call__(
        self,
        executor,
        guider,
        sigmas: Tensor,
        extra_args: dict,
        callback,
        noise: Tensor,
        latent_image: Tensor | None = None,
        denoise_mask: Tensor | None = None,
        disable_pbar: bool = False,
    ):
        sampler = executor.class_obj
        if (
            getattr(sampler, "sampler_function", None) is not self.euler
            or sampler.extra_options.get("s_churn", 0)
            or denoise_mask is not None
            or getattr(guider, "cfg", None) != 1.0
            or guider.inner_model.diffusion_model is not self.assembly.adapter.model
        ):
            raise IntegrationNotImplementedError(
                "LiteCa ComfyUI requires native Euler, CFG 1 and one unmasked model"
            )
        if len(sigmas) < 2 or not bool(torch.all(sigmas[:-1] > sigmas[1:])):
            raise IntegrationNotImplementedError(
                "LiteCa ComfyUI requires a strictly decreasing Euler sigma grid"
            )

        region = DenoisingRegion(self.assembly)
        timesteps = self.model_sampling.timestep(sigmas[:-1]).float()
        region.begin(timesteps, sigmas[:-1])
        cleanup: list[Callable[[], None]] = []

        def current_step() -> int:
            if region.seen:
                if region.expected_step + 1 >= len(timesteps):
                    raise RuntimeError(
                        "unexpected FLUX forward after the last Euler step"
                    )
                # Euler calls the denoiser once per step. The next model call
                # means the previous native latent update has completed.
                region.commit_step(region.prepare_step())
            return region.expected_step

        try:
            bind_model(region, current_step, cleanup)
            result = executor(
                guider,
                sigmas,
                extra_args,
                callback,
                noise,
                latent_image,
                denoise_mask,
                disable_pbar,
            )
            if region.expected_step != len(timesteps) - 1:
                raise RuntimeError("ComfyUI Euler ended before the last LiteCa step")
            region.commit_step(region.prepare_step())
            return result
        finally:
            region.reset()
            for restore in reversed(cleanup):
                restore()


def clone_with_cache(
    model,
    config: LiteCaConfig,
    *,
    schedule: CacheSchedule | None = None,
):
    """Return a patched MODEL. Native module hooks live only during sampling."""
    from comfy.k_diffusion.sampling import sample_euler
    from comfy.ldm.flux.layers import timestep_embedding
    from comfy.ldm.flux.model import Flux
    from comfy.patcher_extension import WrappersMP

    transformer = model.get_model_object("diffusion_model")
    if type(transformer) is not Flux:
        raise IntegrationNotImplementedError("LiteCa ComfyUI requires native FLUX.1")
    wrapper_key = "liteca"
    if model.get_wrappers(WrappersMP.SAMPLER_SAMPLE, wrapper_key):
        raise RuntimeError("a LiteCa ComfyUI patch is already installed")
    assembly = assemble(
        ComfyFluxAdapter(transformer, timestep_embedding), config, schedule=schedule
    )
    wrapped = model.clone()
    wrapped.add_wrapper_with_key(
        WrappersMP.SAMPLER_SAMPLE,
        wrapper_key,
        _EulerWrapper(assembly, model.get_model_object("model_sampling"), sample_euler),
    )
    return wrapped
