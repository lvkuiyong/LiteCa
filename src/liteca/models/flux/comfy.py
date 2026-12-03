# SPDX-FileCopyrightText: 2026 Mian-Heng Shan
# SPDX-License-Identifier: Apache-2.0
#
# Original method: LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration
# Repository: https://github.com/samynhn/LiteCa

"""Bind the native ComfyUI FLUX.1 blocks and gate projections."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass

from torch import Tensor, nn

from liteca.bindings.model import (
    BlockBinding,
    BlockLayout,
    FeatureTap,
    ModelInputs,
    tensor_arg,
)
from liteca.bindings.readout import layer_norm_readout_jvp
from liteca.errors import IntegrationNotImplementedError


@dataclass(frozen=True)
class _FluxReadout:
    head: nn.Module
    conditioning: Tensor

    def evaluate(self, hidden: Tensor) -> Tensor:
        return self.head(hidden.to(self.conditioning.dtype), self.conditioning)

    def jvp_at(self, full_hidden: Tensor, direction: Tensor) -> Tensor:
        _, scale = self.head.adaLN_modulation(self.conditioning[:, None]).chunk(
            2, dim=-1
        )
        return layer_norm_readout_jvp(
            full_hidden, direction, self.head.norm_final, scale, self.head.linear
        )


class ComfyFluxAdapter:
    reference_precision = None
    stream = "image"
    branches = ("cond",)
    shared_gate_basis = True
    base_gates = ()

    def __init__(self, model: nn.Module, timestep_embedding: Callable):
        if (
            model.params.global_modulation
            or not model.double_blocks
            or not model.single_blocks
            or model.final_layer is None
        ):
            raise IntegrationNotImplementedError(
                "LiteCa requires FLUX.1 with local modulation and both block stages"
            )
        self.model = model
        self._timestep_embedding = timestep_embedding
        double = BlockLayout(
            hidden_arg="img",
            context_arg="txt",
            output_index=0,
            input_mutated=True,
            embedding_arg="vec",
        )
        single = BlockLayout(hidden_arg="x", packed_prefix=True, embedding_arg="vec")
        self.blocks = tuple(
            BlockBinding(block, double) for block in model.double_blocks
        ) + tuple(BlockBinding(block, single) for block in model.single_blocks)
        self.features = tuple(
            tap
            for block in model.double_blocks
            for tap in (FeatureTap(block.img_attn.proj), FeatureTap(block.img_mlp))
        ) + tuple(
            FeatureTap(block.linear2, packed_prefix=True)
            for block in model.single_blocks
        )
        self._modulations = tuple(
            block.img_mod for block in model.double_blocks
        ) + tuple(block.modulation for block in model.single_blocks)

    def model_inputs(self, inputs: Mapping[str, object]) -> ModelInputs:
        latent = tensor_arg(inputs, "x")
        text = tensor_arg(inputs, "context")
        timestep = tensor_arg(inputs, "timestep")
        options = inputs.get("transformer_options") or {}
        extras = inputs.get("kwargs") or {}
        if (
            latent.shape[0] != 1
            or timestep.shape != (1,)
            or latent.dtype != self.model.img_in.weight.dtype
            or options.get("cond_or_uncond", [0]) != [0]
            or options.get("patches")
            or options.get("patches_replace")
            or inputs.get("control") is not None
            or inputs.get("ref_latents") is not None
            or any(
                extras.get(key) is not None
                for key in ("view_grid", "token_keep", "attention_mask", "attn_mask")
            )
        ):
            raise IntegrationNotImplementedError(
                "LiteCa ComfyUI supports plain FLUX.1 text-to-image at batch size "
                "one with a single conditional evaluation per Euler step"
            )
        pooled = inputs.get("y")
        if pooled is None:
            pooled = latent.new_zeros((1, self.model.params.vec_in_dim))
        guidance = inputs.get("guidance")
        conditioning = (pooled, text)
        if guidance is not None:
            conditioning += (tensor_arg(inputs, "guidance"),)
        return ModelInputs(timestep, latent, text.shape[1], conditioning)

    def to_model_timestep(self, timesteps: Tensor, inputs: ModelInputs) -> Tensor:
        return timesteps.to(inputs.timestep)

    def gate_table(self, timesteps: Tensor, inputs: ModelInputs) -> tuple[Tensor, ...]:
        pooled, _, *guidance = inputs.conditioning
        timesteps = timesteps.to(inputs.timestep)
        dtype = self.model.img_in.weight.dtype
        vec = self.model.time_in(self._timestep_embedding(timesteps, 256).to(dtype))
        if self.model.params.guidance_embed and guidance:
            values = guidance[0].expand_as(timesteps)
            vec = vec + self.model.guidance_in(
                self._timestep_embedding(values, 256).to(dtype)
            )
        if self.model.vector_in is not None:
            vec = vec + self.model.vector_in(
                pooled[:, : self.model.params.vec_in_dim].expand(len(timesteps), -1)
            )
        return tuple(
            part.gate
            for modulation in self._modulations
            for part in modulation(vec)
            if part is not None
        )

    def readout(
        self,
        block_inputs: Mapping[str, object],
        *,
        model_inputs: ModelInputs | None = None,
    ) -> _FluxReadout:
        return _FluxReadout(self.model.final_layer, tensor_arg(block_inputs, "vec"))
