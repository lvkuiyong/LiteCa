# SPDX-FileCopyrightText: 2026 Mian-Heng Shan
# SPDX-License-Identifier: Apache-2.0
#
# Original method: LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration
# Repository: https://github.com/samynhn/LiteCa

"""FLUX.1 block layout and modulation mapping for the shared cache backend."""

from __future__ import annotations

from collections.abc import Mapping
from inspect import signature

from torch import Tensor, nn

from liteca.bindings.model import (
    BlockBinding,
    BlockLayout,
    FeatureTap,
    GateProjection,
    ModelInputs,
    tensor_arg,
)
from liteca.bindings.readout import AdaptiveLayerNormReadout
from liteca.errors import IntegrationNotImplementedError


class FluxAdapter:
    reference_precision = "weighted"
    stream = "image"
    branches = ("cond",)
    shared_gate_basis = True
    base_gates = ()

    def __init__(self, model: nn.Module):
        self.model = model
        double_layout = BlockLayout(context_arg="encoder_hidden_states", output_index=1)
        blocks, features, gates = [], [], []
        for block in model.transformer_blocks:
            blocks.append(BlockBinding(block, double_layout))
            features.extend(
                (FeatureTap(block.attn, output_index=0), FeatureTap(block.ff))
            )
            gates.append(GateProjection(block.norm1, 6, (2, 5)))
        for block in model.single_transformer_blocks:
            # Older Diffusers packs text and image before the single block.
            # In newer versions the block receives the streams separately.
            packed = (
                "encoder_hidden_states"
                not in signature(getattr(block, "forward")).parameters
            )
            layout = BlockLayout(packed_prefix=True) if packed else double_layout
            blocks.append(BlockBinding(block, layout))
            features.append(FeatureTap(block.proj_out, packed_prefix=True))
            gates.append(GateProjection(block.norm, 3, (2,)))
        if not blocks:
            raise IntegrationNotImplementedError(
                "FLUX requires at least one transformer block"
            )
        self.blocks = tuple(blocks)
        self.features = tuple(features)
        self._gates = tuple(gates)
        n = len(model.transformer_blocks)
        self.gate_order = (
            *range(0, 2 * n, 2),
            *range(1, 2 * n, 2),
            *range(2 * n, len(self.features)),
        )

    def model_inputs(self, inputs: Mapping[str, object]) -> ModelInputs:
        if (
            inputs.get("joint_attention_kwargs")
            or inputs.get("controlnet_block_samples") is not None
            or inputs.get("controlnet_single_block_samples") is not None
            or getattr(self.model, "peft_config", None)
        ):
            raise IntegrationNotImplementedError(
                "LiteCa FLUX currently supports plain text-to-image "
                "without ControlNet, LoRA or attention kwargs"
            )
        latent = tensor_arg(inputs, "hidden_states")
        context = tensor_arg(inputs, "encoder_hidden_states")
        pooled = tensor_arg(inputs, "pooled_projections")
        timestep = tensor_arg(inputs, "timestep")
        guidance = inputs.get("guidance")
        if latent.shape[0] != 1 or timestep.shape != (1,):
            raise IntegrationNotImplementedError(
                "LiteCa FLUX currently supports batch size 1"
            )
        conditioning = (pooled, context)
        if guidance is not None:
            conditioning += (tensor_arg(inputs, "guidance"),)
        return ModelInputs(timestep, latent, context.shape[1], conditioning)

    def to_model_timestep(self, timesteps: Tensor, inputs: ModelInputs) -> Tensor:
        return (
            timesteps.to(device=inputs.latent.device, dtype=inputs.latent.dtype) / 1000
        )

    def gate_table(self, timesteps: Tensor, inputs: ModelInputs) -> tuple[Tensor, ...]:
        pooled, _, *guidance = inputs.conditioning
        timesteps = (timesteps.to(pooled.device) / 1000).to(
            self.model.x_embedder.weight.dtype
        ) * 1000
        pooled = pooled.expand(len(timesteps), -1)
        if guidance:
            scale = guidance[0].to(timesteps).expand_as(timesteps) * 1000
            embedding = self.model.time_text_embed(timesteps, scale, pooled)
        else:
            embedding = self.model.time_text_embed(timesteps, pooled)
        return tuple(
            gate for projection in self._gates for gate in projection.extract(embedding)
        )

    def readout(
        self,
        block_inputs: Mapping[str, object],
        *,
        model_inputs: ModelInputs | None = None,
    ) -> AdaptiveLayerNormReadout:
        return AdaptiveLayerNormReadout(
            self.model.norm_out,
            self.model.proj_out,
            tensor_arg(block_inputs, "temb"),
            reference_jvp=True,
        )
