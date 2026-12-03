# SPDX-FileCopyrightText: 2026 Mian-Heng Shan
# SPDX-License-Identifier: Apache-2.0
#
# Original method: LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration
# Repository: https://github.com/samynhn/LiteCa

"""Qwen-Image text-to-image binding. The cache region retains image tokens."""

from collections.abc import Mapping

from torch import Tensor, nn
from torch.nn import functional

from liteca.bindings.model import (
    BlockBinding,
    BlockLayout,
    FeatureTap,
    GateTap,
    ModelInputs,
    tensor_arg,
)
from liteca.bindings.readout import AdaptiveLayerNormReadout
from liteca.errors import IntegrationNotImplementedError


class QwenImageAdapter:
    reference_precision = "tensor"
    stream = "image"
    branches = ("cond", "uncond")
    shared_gate_basis = True

    def __init__(self, model: nn.Module):
        config = model.config
        if any(
            config.get(key, False)
            for key in (
                "zero_cond_t",
                "use_additional_t_cond",
                "use_layer3d_rope",
                "guidance_embeds",
            )
        ):
            raise IntegrationNotImplementedError(
                "LiteCa Qwen currently supports standard text-to-image modulation"
            )
        self.model = model
        layout = BlockLayout(context_arg="encoder_hidden_states", output_index=1)
        self.blocks = tuple(
            BlockBinding(block, layout) for block in model.transformer_blocks
        )
        if not self.blocks:
            raise IntegrationNotImplementedError(
                "Qwen-Image requires at least one transformer block"
            )
        self.features = tuple(
            tap
            for block in model.transformer_blocks
            for tap in (
                FeatureTap(block.attn, output_index=0),
                FeatureTap(block.img_mlp),
            )
        )
        self.base_gates = tuple(
            GateTap(block.img_mod, 6, (2, 5)) for block in model.transformer_blocks
        )

    def model_inputs(self, inputs: Mapping[str, object]) -> ModelInputs:
        if (
            inputs.get("attention_kwargs")
            or inputs.get("controlnet_block_samples") is not None
            or inputs.get("additional_t_cond") is not None
            or inputs.get("guidance") is not None
            or getattr(self.model, "peft_config", None)
        ):
            raise IntegrationNotImplementedError(
                "LiteCa Qwen requires plain text-to-image conditioning"
            )
        latent = tensor_arg(inputs, "hidden_states")
        context = tensor_arg(inputs, "encoder_hidden_states")
        timestep = tensor_arg(inputs, "timestep")
        if latent.shape[0] != 1 or timestep.shape != (1,):
            raise IntegrationNotImplementedError(
                "LiteCa Qwen currently supports batch size 1"
            )
        conditioning = (context,)
        if inputs.get("encoder_hidden_states_mask") is not None:
            conditioning += (tensor_arg(inputs, "encoder_hidden_states_mask"),)
        shapes = tuple(
            tuple(tuple(shape) for shape in sample) for sample in inputs["img_shapes"]
        )
        lengths = tuple(inputs.get("txt_seq_lens") or ())
        return ModelInputs(
            timestep, latent, context.shape[1], conditioning, (shapes, lengths)
        )

    def to_model_timestep(self, timesteps: Tensor, inputs: ModelInputs) -> Tensor:
        return (
            timesteps.to(device=inputs.latent.device, dtype=inputs.latent.dtype) / 1000
        )

    def gate_table(self, timesteps: Tensor, inputs: ModelInputs) -> tuple[Tensor, ...]:
        dtype = self.model.img_in.weight.dtype
        sigma = timesteps.float() / 1000
        actual = (
            ((sigma.to(inputs.latent.device) * 1000).to(dtype) / 1000).to(dtype).float()
        )
        embedder = self.model.time_text_embed.timestep_embedder
        projection = self.model.time_text_embed.time_proj(actual).float()
        hidden = functional.silu(
            projection @ embedder.linear_1.weight.float().T
            + embedder.linear_1.bias.float()
        )
        temb = (
            hidden @ embedder.linear_2.weight.float().T + embedder.linear_2.bias.float()
        )
        activated = functional.silu(temb)
        return tuple(
            gate
            for tap in self.base_gates
            for gate in tap.select(
                activated @ tap.module[1].weight.float().T + tap.module[1].bias.float()
            )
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
