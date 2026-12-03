# SPDX-FileCopyrightText: 2026 Mian-Heng Shan
# SPDX-License-Identifier: Apache-2.0
#
# Original method: LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration
# Repository: https://github.com/samynhn/LiteCa

"""HunyuanVideo 1.0 text-to-video gate and block bindings."""

from collections.abc import Mapping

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


class HunyuanVideoAdapter:
    reference_precision = None
    stream = "video"
    branches = ("cond", "uncond")
    shared_gate_basis = False
    base_gates = ()

    def __init__(self, model: nn.Module):
        if getattr(model.config, "image_condition_type", None) is not None:
            raise IntegrationNotImplementedError(
                "LiteCa HunyuanVideo supports the text-to-video transformer"
            )
        self.model = model
        layout = BlockLayout(context_arg="encoder_hidden_states", output_index=0)
        blocks, features, gates = [], [], []
        for block in model.transformer_blocks:
            blocks.append(BlockBinding(block, layout))
            features.extend(
                (FeatureTap(block.attn, output_index=0), FeatureTap(block.ff))
            )
            gates.append(GateProjection(block.norm1, 6, (2, 5)))
        for block in model.single_transformer_blocks:
            blocks.append(BlockBinding(block, layout))
            # The single-block projection packs video tokens before text.
            features.append(FeatureTap(block.proj_out, packed_suffix=True))
            gates.append(GateProjection(block.norm, 3, (2,)))
        if not blocks:
            raise IntegrationNotImplementedError(
                "HunyuanVideo requires at least one transformer block"
            )
        self.blocks = tuple(blocks)
        self.features = tuple(features)
        self._gates = tuple(gates)

    def model_inputs(self, inputs: Mapping[str, object]) -> ModelInputs:
        latent = tensor_arg(inputs, "hidden_states")
        timestep = tensor_arg(inputs, "timestep")
        if (
            latent.shape[0] != 1
            or timestep.shape != (1,)
            or inputs.get("attention_kwargs")
            or getattr(self.model, "peft_config", None)
        ):
            raise IntegrationNotImplementedError(
                "LiteCa HunyuanVideo supports text-to-video at batch size 1 "
                "with standard attention"
            )
        context = tensor_arg(inputs, "encoder_hidden_states")
        conditioning = (
            tensor_arg(inputs, "pooled_projections"),
            context,
            tensor_arg(inputs, "encoder_attention_mask"),
        )
        if inputs.get("guidance") is not None:
            conditioning += (tensor_arg(inputs, "guidance"),)
        return ModelInputs(timestep, latent, context.shape[1], conditioning)

    def to_model_timestep(self, timesteps: Tensor, inputs: ModelInputs) -> Tensor:
        return timesteps.to(inputs.timestep)

    def gate_table(self, timesteps: Tensor, inputs: ModelInputs) -> tuple[Tensor, ...]:
        timesteps = self.to_model_timestep(timesteps, inputs)
        pooled, _, _, *guidance = inputs.conditioning
        guidance_embedding_input = (
            guidance[0].expand_as(timesteps) if guidance else None
        )
        embedding, _ = self.model.time_text_embed(
            timesteps, pooled.expand(len(timesteps), -1), guidance_embedding_input
        )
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
            self.model.norm_out, self.model.proj_out, tensor_arg(block_inputs, "temb")
        )
