# SPDX-FileCopyrightText: 2026 Mian-Heng Shan
# SPDX-License-Identifier: Apache-2.0
#
# Original method: LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration
# Repository: https://github.com/samynhn/LiteCa

"""Bind text-to-video-and-audio MiniMax-H3 to the shared LiteCa runtime."""

from collections.abc import Mapping
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from liteca.bindings.model import (
    BlockBinding,
    BlockLayout,
    BlockOutput,
    FeatureTap,
    GateTap,
    ModelInputs,
    Scheduler,
    StreamLayout,
    tensor_arg,
)
from liteca.errors import IntegrationNotImplementedError

_VIDEO, _TEXT, _AUDIO = range(3)
_MODALITIES = 3
_TTC_SAMPLES = 256


@dataclass(frozen=True, kw_only=True)
class _PackedInputs(ModelInputs):
    row_timesteps: Tensor
    token_tags: Tensor
    rows: tuple[Tensor, Tensor, Tensor]


@dataclass(frozen=True)
class _PackedGateTap(GateTap):
    def select(
        self, gates: BlockOutput, inputs: ModelInputs | None = None
    ) -> tuple[Tensor, ...]:
        assert isinstance(inputs, _PackedInputs)
        if not isinstance(gates, tuple):
            raise TypeError("MiniMax-H3 AdaLN returns a tuple of modulation tensors")
        rows = inputs.row_timesteps * _MODALITIES + inputs.token_tags
        return tuple(gates[index].index_select(0, rows) for index in self.indices)


@dataclass(frozen=True)
class _PackedFeatureTap(FeatureTap):
    def select_weights(
        self, weights: tuple[Tensor, ...], inputs: ModelInputs
    ) -> tuple[Tensor, ...]:
        assert isinstance(inputs, _PackedInputs)
        return tuple(weight.index_select(0, inputs.token_tags) for weight in weights)


@dataclass(frozen=True)
class _Readout:
    norm: nn.Module
    embedding: Tensor
    row_timesteps: Tensor
    outputs: tuple[tuple[Tensor, nn.Linear], ...]

    def evaluate(self, hidden: Tensor) -> Tensor:
        return torch.cat(
            [
                projection(
                    self.norm(
                        hidden.index_select(1, rows).to(self.norm.linear.weight.dtype),
                        self.embedding,
                        self.row_timesteps.index_select(0, rows),
                    ).to(projection.weight.dtype)
                )
                .float()
                .flatten()
                for rows, projection in self.outputs
            ]
        )

    def jvp_at(self, full_hidden: Tensor, direction: Tensor) -> Tensor:
        _, scale = (
            self.norm.linear(F.silu(self.embedding).to(self.norm.linear.weight.dtype))
            .float()
            .chunk(2, dim=-1)
        )
        outputs = []
        for rows, projection in self.outputs:
            hidden = full_hidden.index_select(1, rows).float()
            vector = direction.index_select(1, rows).float()
            norm = self.norm.norm
            rms = torch.sqrt((hidden * hidden).mean(-1, keepdim=True) + norm.eps)
            unit = hidden / rms
            tangent = (vector - unit * (unit * vector).mean(-1, keepdim=True)) / rms
            if norm.weight is not None:
                tangent = tangent * norm.weight.float()
            gains = scale.index_select(0, self.row_timesteps.index_select(0, rows))
            outputs.append(
                F.linear(tangent * (1.0 + gains), projection.weight.float()).flatten()
            )
        return torch.cat(outputs)


class MiniMaxH3Adapter:
    """Describe the model tensors in one packed denoising region."""

    branches = ("cond",)
    stream = "packed"
    stream_names = ("video", "text", "audio")
    shared_gate_basis = True
    reference_precision = "packed"

    def __init__(self, model: nn.Module, audio_scheduler: Scheduler):
        self.model = model
        self.additional_schedulers = (audio_scheduler,)
        layout = BlockLayout()
        self.blocks = tuple(
            BlockBinding(block, layout) for block in model.transformer_blocks
        )
        if not self.blocks:
            raise IntegrationNotImplementedError("MiniMax-H3 needs transformer blocks")
        self.features = tuple(
            _PackedFeatureTap(module)
            for block in model.transformer_blocks
            for module in (block.attn, block.ff)
        )
        self.base_gates = tuple(
            _PackedGateTap(block.adaln_proj, 6, (2, 5))
            for block in model.transformer_blocks
        )

    def model_inputs(self, inputs: Mapping[str, object]) -> _PackedInputs:
        video = tensor_arg(inputs, "hidden_states")
        audio = tensor_arg(inputs, "audio_hidden_states")
        text = tensor_arg(inputs, "encoder_hidden_states")
        video_rows = tensor_arg(inputs, "video_indices")
        audio_rows = tensor_arg(inputs, "audio_indices")
        text_rows = tensor_arg(inputs, "text_indices")
        tags = tensor_arg(inputs, "token_tags")
        if (
            video.shape[0] != 1
            or not video_rows.numel()
            or not audio_rows.numel()
            or inputs.get("attention_kwargs")
        ):
            raise IntegrationNotImplementedError(
                "LiteCa MiniMax-H3 requires plain t2va"
            )
        return _PackedInputs(
            timestep=tensor_arg(inputs, "timestep"),
            latent=video,
            text_tokens=text.shape[1],
            conditioning=(
                text,
                tags,
                video_rows,
                audio_rows,
                text_rows,
                tensor_arg(inputs, "position_ids"),
            ),
            layout_key=(video.shape, audio.shape),
            row_timesteps=tensor_arg(inputs, "timestep_indices"),
            token_tags=tags,
            rows=(video_rows, text_rows, audio_rows),
        )

    def validate_timesteps(
        self, inputs: ModelInputs, video_timestep: Tensor, step: int
    ) -> None:
        assert isinstance(inputs, _PackedInputs)
        expected = torch.stack(
            (
                video_timestep,
                video_timestep,
                self.additional_schedulers[0].timesteps[step],
            )
        ).to(inputs.timestep)
        actual = inputs.timestep.index_select(0, inputs.row_timesteps)
        if not torch.equal(actual, expected.index_select(0, inputs.token_tags)):
            raise IntegrationNotImplementedError(
                "LiteCa MiniMax-H3 supports t2va without reference or keyframe tokens"
            )

    def gate_tables(self, video_timesteps: Tensor) -> tuple[Tensor, ...]:
        """Return native gate trajectories in the packed row tag order."""
        audio_timesteps = self.additional_schedulers[0].timesteps
        devices = next(self.model.time_embedder.parameters())
        groups = []
        for tag, timesteps in (
            (_VIDEO, video_timesteps),
            (_TEXT, video_timesteps),
            (_AUDIO, audio_timesteps),
        ):
            timestep = timesteps.to(device=devices.device, dtype=torch.float32)
            embedding = self.model.time_embedder(
                self.model.time_proj(timestep).to(devices.dtype)
            )
            gates = []
            for block in self.model.transformer_blocks:
                chunks = block.adaln_proj(embedding)
                gates.extend(
                    chunks[index][tag::_MODALITIES].float() for index in (2, 5)
                )
            groups.append(torch.stack(gates, dim=1))
        return tuple(groups)

    def stream_layouts(self, inputs: ModelInputs) -> tuple[StreamLayout, ...]:
        assert isinstance(inputs, _PackedInputs)
        return tuple(
            StreamLayout(name, rows, has_readout=name != "text")
            for name, rows in zip(self.stream_names, inputs.rows, strict=True)
        )

    def stream_readouts(
        self, block_inputs: Mapping[str, object], inputs: ModelInputs
    ) -> Mapping[str, _Readout]:
        assert isinstance(inputs, _PackedInputs)
        embedding = tensor_arg(block_inputs, "temb")
        return {
            self.stream_names[index]: _Readout(
                self.model.norm_out,
                embedding,
                inputs.row_timesteps.index_select(0, rows),
                ((_sample_offsets(rows), head),),
            )
            for index, head in (
                (_VIDEO, self.model.proj_out),
                (_AUDIO, self.model.audio_proj_out),
            )
            if (rows := inputs.rows[index]).numel()
        }

    def readout(
        self,
        block_inputs: Mapping[str, object],
        *,
        model_inputs: ModelInputs | None = None,
    ) -> _Readout:
        assert isinstance(model_inputs, _PackedInputs)
        heads = (self.model.proj_out, self.model.audio_proj_out)
        sampled = []
        rows_by_head = model_inputs.rows[_VIDEO], model_inputs.rows[_AUDIO]
        for rows, projection in zip(rows_by_head, heads, strict=True):
            sampled.append((rows.index_select(0, _sample_offsets(rows)), projection))
        return _Readout(
            self.model.norm_out,
            tensor_arg(block_inputs, "temb"),
            model_inputs.row_timesteps,
            tuple(sampled),
        )


def _sample_offsets(rows: Tensor) -> Tensor:
    return torch.linspace(
        0, len(rows) - 1, min(len(rows), _TTC_SAMPLES), device=rows.device
    ).long()
