# SPDX-FileCopyrightText: 2026 Mian-Heng Shan
# SPDX-License-Identifier: Apache-2.0
#
# Original method: LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration
# Repository: https://github.com/samynhn/LiteCa

"""Model bindings describe the native blocks and the tensors LiteCa consumes."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import torch
from torch import Tensor, nn

from liteca.core.ports import Readout
from liteca.core.precision import Precision

BlockOutput = Tensor | tuple[Tensor, ...]


def tensor_arg(inputs: Mapping[str, object], name: str) -> Tensor:
    value = inputs.get(name)
    if not isinstance(value, Tensor):
        raise ValueError(f"{name} must be a tensor")
    return value


@dataclass(frozen=True)
class ModelInputs:
    timestep: Tensor
    latent: Tensor
    text_tokens: int
    conditioning: tuple[Tensor, ...]
    layout_key: tuple = ()


@dataclass(frozen=True)
class BlockLayout:
    """Select and replace the cached stream while preserving the native ABI."""

    hidden_arg: str = "hidden_states"
    context_arg: str | None = None
    output_index: int | None = None
    packed_prefix: bool = False
    input_mutated: bool = False
    embedding_arg: str = "temb"

    def input_hidden(self, inputs: Mapping[str, object], text_tokens: int) -> Tensor:
        hidden = tensor_arg(inputs, self.hidden_arg)
        return hidden[:, text_tokens:] if self.packed_prefix else hidden

    def anchor_input(self, inputs: Mapping[str, object], text_tokens: int) -> Tensor:
        hidden = self.input_hidden(inputs, text_tokens)
        return hidden.clone() if self.input_mutated else hidden

    def output_hidden(self, output: BlockOutput, text_tokens: int) -> Tensor:
        hidden = output if self.output_index is None else output[self.output_index]
        if not isinstance(hidden, Tensor):
            raise RuntimeError("native block returned an unexpected output layout")
        return hidden[:, text_tokens:] if self.packed_prefix else hidden

    def skip_output(
        self,
        inputs: Mapping[str, object],
        text_tokens: int,
        prediction: Tensor | None,
    ) -> BlockOutput:
        hidden = tensor_arg(inputs, self.hidden_arg)
        if prediction is not None:
            prediction = prediction.to(hidden.dtype)
            hidden = (
                torch.cat((hidden[:, :text_tokens], prediction), dim=1)
                if self.packed_prefix
                else prediction
            )
        if self.output_index is None:
            return hidden
        if self.context_arg is None:
            raise RuntimeError("a tuple block output requires a context input")
        context = tensor_arg(inputs, self.context_arg)
        return (context, hidden) if self.output_index == 1 else (hidden, context)


@dataclass(frozen=True)
class BlockBinding:
    module: nn.Module
    layout: BlockLayout


@dataclass(frozen=True)
class FeatureTap:
    module: nn.Module
    output_index: int | None = None
    packed_prefix: bool = False
    packed_suffix: bool = False

    def select(self, output: BlockOutput, text_tokens: int) -> Tensor:
        feature = output if self.output_index is None else output[self.output_index]
        if not isinstance(feature, Tensor):
            raise RuntimeError("feature hook received an unexpected output layout")
        if self.packed_prefix:
            return feature[:, text_tokens:]
        if self.packed_suffix and text_tokens:
            return feature[:, :-text_tokens]
        return feature

    def select_weights(
        self, weights: tuple[Tensor, ...], inputs: ModelInputs
    ) -> tuple[Tensor, ...]:
        return weights


@dataclass(frozen=True)
class GateProjection:
    """Evaluate AdaLN gate channels from a timestep embedding."""

    norm: nn.Module
    chunks: int
    indices: tuple[int, ...]

    def extract(self, embedding: Tensor) -> tuple[Tensor, ...]:
        projected = self.norm.linear(self.norm.silu(embedding))
        parts = projected.chunk(self.chunks, dim=-1)
        return tuple(parts[index][:, None].contiguous() for index in self.indices)


@dataclass(frozen=True)
class GateTap:
    """Select channel chunks from a native modulation projection."""

    module: nn.Module
    chunks: int
    indices: tuple[int, ...]

    def select(
        self, projected: BlockOutput, inputs: ModelInputs | None = None
    ) -> tuple[Tensor, ...]:
        if not isinstance(projected, Tensor):
            raise TypeError("expected a native gate projection tensor")
        parts = projected.chunk(self.chunks, dim=-1)
        return tuple(parts[index][:, None].contiguous() for index in self.indices)


class Scheduler(Protocol):
    @property
    def timesteps(self) -> Tensor: ...

    @property
    def step_index(self) -> int | None: ...


class ModelAdapter(Protocol):
    """Bind one contiguous denoising region."""

    model: nn.Module
    blocks: tuple[BlockBinding, ...]
    features: tuple[FeatureTap, ...]
    stream: str
    # Gates for an accumulated base, in feature order. Empty means use the endpoints.
    base_gates: tuple[GateTap, ...]
    branches: tuple[str, ...]
    # Only branches in a common basis can pool TTC statistics.
    shared_gate_basis: bool
    reference_precision: Precision | None

    def model_inputs(self, inputs: Mapping[str, object]) -> ModelInputs: ...
    def readout(
        self,
        block_inputs: Mapping[str, object],
        *,
        model_inputs: ModelInputs | None = None,
    ) -> Readout: ...


class SingleScheduleAdapter(ModelAdapter, Protocol):
    def to_model_timestep(self, timesteps: Tensor, inputs: ModelInputs) -> Tensor: ...
    def gate_table(
        self, timesteps: Tensor, inputs: ModelInputs
    ) -> tuple[Tensor, ...]: ...


@dataclass(frozen=True)
class StreamLayout:
    name: str
    rows: Tensor
    has_readout: bool


@runtime_checkable
class PackedScheduleAdapter(ModelAdapter, Protocol):
    """Bind packed row timesteps and a joint gate basis across scheduler grids."""

    additional_schedulers: tuple[Scheduler, ...]
    stream_names: tuple[str, ...]

    def validate_timesteps(
        self, inputs: ModelInputs, video_timestep: Tensor, step: int
    ) -> None: ...
    def gate_tables(self, timesteps: Tensor) -> tuple[Tensor, ...]: ...
    def stream_layouts(self, inputs: ModelInputs) -> tuple[StreamLayout, ...]: ...
    def stream_readouts(
        self, block_inputs: Mapping[str, object], inputs: ModelInputs
    ) -> Mapping[str, Readout]: ...
