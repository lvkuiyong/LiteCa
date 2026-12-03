# SPDX-FileCopyrightText: 2026 Mian-Heng Shan
# SPDX-License-Identifier: Apache-2.0
#
# Original method: LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration
# Repository: https://github.com/samynhn/LiteCa

"""Wan text-to-video gate and readout bindings."""

from collections.abc import Mapping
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
from liteca.models.wan.schedule_features import read_timestep_embedding


@dataclass(frozen=True)
class _WanReadout:
    norm: nn.LayerNorm
    projection: nn.Linear
    shift: Tensor
    scale: Tensor

    def evaluate(self, hidden: Tensor) -> Tensor:
        hidden = self.norm(hidden.float()) * (1 + self.scale) + self.shift
        return self.projection(hidden.to(self.projection.weight.dtype))

    def jvp_at(self, full_hidden: Tensor, direction: Tensor) -> Tensor:
        return layer_norm_readout_jvp(
            full_hidden, direction, self.norm, self.scale, self.projection
        )


class WanAdapter:
    reference_precision = None
    stream = "video"
    branches = ("cond", "uncond")
    shared_gate_basis = True
    base_gates = ()

    def __init__(self, model: nn.Module):
        if model.config.image_dim is not None or not model.blocks:
            raise IntegrationNotImplementedError(
                "LiteCa Wan requires a text-to-video transformer with blocks"
            )
        self.model = model
        layout = BlockLayout()
        self.blocks = tuple(BlockBinding(block, layout) for block in model.blocks)
        # Cross-attention is ungated and contributes to the measured base residual.
        self.features = tuple(
            tap
            for block in model.blocks
            for tap in (FeatureTap(block.attn1), FeatureTap(block.ffn))
        )

    def model_inputs(self, inputs: Mapping[str, object]) -> ModelInputs:
        latent = tensor_arg(inputs, "hidden_states")
        timestep = tensor_arg(inputs, "timestep")
        context = tensor_arg(inputs, "encoder_hidden_states")
        if (
            latent.shape[0] != 1
            or timestep.shape != (1,)
            or inputs.get("encoder_hidden_states_image") is not None
            or inputs.get("attention_kwargs")
            or getattr(self.model, "peft_config", None)
        ):
            raise IntegrationNotImplementedError(
                "LiteCa Wan supports text-to-video at batch size 1 with scalar "
                "timesteps and standard attention"
            )
        return ModelInputs(timestep, latent, 0, (context,))

    def to_model_timestep(self, timesteps: Tensor, inputs: ModelInputs) -> Tensor:
        return timesteps.to(inputs.timestep)

    def _time_embedding(self, timesteps: Tensor, inputs: ModelInputs) -> Tensor:
        return read_timestep_embedding(
            self.model, self.to_model_timestep(timesteps, inputs)
        ).to(inputs.conditioning[0])

    def gate_table(self, timesteps: Tensor, inputs: ModelInputs) -> tuple[Tensor, ...]:
        embedder = self.model.condition_embedder
        time = self._time_embedding(timesteps, inputs)
        modulation = embedder.time_proj(embedder.act_fn(time)).float()
        modulation = modulation.unflatten(1, (6, -1))
        gates = []
        for block in self.model.blocks:
            parts = (block.scale_shift_table + modulation).chunk(6, dim=1)
            gates.extend((parts[2], parts[5]))
        return tuple(gates)

    def readout(
        self,
        block_inputs: Mapping[str, object],
        *,
        model_inputs: ModelInputs | None = None,
    ) -> _WanReadout:
        if model_inputs is None:
            raise ValueError("Wan readout requires model inputs")
        time = self._time_embedding(model_inputs.timestep, model_inputs)
        shift, scale = (self.model.scale_shift_table + time[:, None]).chunk(2, dim=1)
        return _WanReadout(self.model.norm_out, self.model.proj_out, shift, scale)
