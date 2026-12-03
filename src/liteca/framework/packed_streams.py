# SPDX-FileCopyrightText: 2026 Mian-Heng Shan
# SPDX-License-Identifier: Apache-2.0
#
# Original method: LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration
# Repository: https://github.com/samynhn/LiteCa

"""Manage independent cache histories inside a packed denoising region."""

from collections.abc import Mapping
from dataclasses import dataclass

import torch
from torch import Tensor

from liteca.bindings.model import StreamLayout
from liteca.config import LiteCaConfig
from liteca.core.accumulation import ResidualAccumulator
from liteca.core.ports import Readout
from liteca.core.precision import pooled_reference_basis
from liteca.core.runtime import AnchorProposal, AnchorUpdate, LiteCaRuntime
from liteca.core.types import AnchorObservation, CacheNode, Query
from liteca.framework.assembly import Assembly


@dataclass(frozen=True)
class PackedBasis:
    coordinates: Tensor
    weights: tuple[tuple[Tensor, ...], ...]


def _weights_by_feature(weights: Tensor) -> tuple[tuple[Tensor, ...], ...]:
    return tuple(tuple(feature.unbind(0)) for feature in weights.unbind(dim=1))


def decompose_packed_basis(
    tables: tuple[Tensor, ...],
    ranks: tuple[int, ...],
    config: LiteCaConfig,
    dtype: torch.dtype,
) -> tuple[PackedBasis, ...]:
    """Use the native gate data with the configured rank and basis budgets."""
    if config.rank_scope == "global":
        coordinates, weights = pooled_reference_basis(tables, ranks[0])
        packed = torch.stack(weights, dim=2).to(dtype)
        return (PackedBasis(coordinates.to(dtype), _weights_by_feature(packed)),)

    if config.basis_scope == "shared":
        coordinates, weights = pooled_reference_basis(tables, max(ranks))
        return tuple(
            PackedBasis(
                coordinates[:, :rank].to(dtype).contiguous(),
                _weights_by_feature(weight[:rank].to(dtype).contiguous()),
            )
            for rank, weight in zip(ranks, weights, strict=True)
        )

    bases = []
    for table, rank in zip(tables, ranks, strict=True):
        coordinates, (weights,) = pooled_reference_basis((table,), rank)
        bases.append(
            PackedBasis(coordinates.to(dtype), _weights_by_feature(weights.to(dtype)))
        )
    return tuple(bases)


def stream_ranks(names: tuple[str, ...], config: LiteCaConfig) -> tuple[int, ...]:
    overrides = dict(config.stream_ranks)
    return tuple(overrides.get(name, config.gate_rank) for name in names)


@dataclass(frozen=True)
class _Stream:
    layout: StreamLayout
    rank: int
    runtime: LiteCaRuntime


@dataclass(frozen=True)
class PackedStreamRuntime:
    """One LiteCa runtime per stream with a shared denoising schedule."""

    streams: tuple[_Stream, ...]

    @classmethod
    def create(
        cls, assembly: Assembly, layouts: tuple[StreamLayout, ...]
    ) -> "PackedStreamRuntime":
        rows = torch.cat([layout.rows for layout in layouts])
        if not rows.numel() or not torch.equal(
            rows.sort().values, torch.arange(rows.numel(), device=rows.device)
        ):
            raise ValueError("packed stream rows must partition the denoising region")
        ranks = stream_ranks(tuple(layout.name for layout in layouts), assembly.config)
        return cls(
            tuple(
                _Stream(
                    layout,
                    rank,
                    assembly.create_runtime(rank, has_readout=layout.has_readout),
                )
                for layout, rank in zip(layouts, ranks, strict=True)
                if layout.rows.numel()
            )
        )

    def for_step(
        self,
        step: int,
        bases: Mapping[str, PackedBasis],
        model_dtype: torch.dtype | None,
    ) -> "PackedStreamStep":
        return PackedStreamStep(
            self.streams,
            tuple(bases[stream.layout.name] for stream in self.streams),
            step,
            model_dtype,
        )

    def resolve(
        self, proposals: tuple[AnchorProposal, ...]
    ) -> tuple[AnchorUpdate, ...]:
        return tuple(
            stream.runtime.resolve_anchors((proposal,))[0]
            for stream, proposal in zip(self.streams, proposals, strict=True)
        )

    def commit(self, updates: tuple[AnchorUpdate, ...]) -> None:
        for stream, update in zip(self.streams, updates, strict=True):
            stream.runtime.commit(update)


@dataclass
class PackedStreamStep:
    streams: tuple[_Stream, ...]
    bases: tuple[PackedBasis, ...]
    step: int
    model_dtype: torch.dtype | None
    accumulators: tuple[ResidualAccumulator, ...] = ()

    def begin_anchor(self, hidden: Tensor) -> None:
        self.accumulators = tuple(
            ResidualAccumulator(
                hidden[:, : stream.layout.rows.numel()],
                stream.rank,
                residual_dtype=self.model_dtype or hidden.dtype,
                native_banks=True,
                bank_dtype=self.model_dtype,
            )
            for stream in self.streams
        )

    def add(self, feature: Tensor, gate: Tensor, index: int) -> None:
        for stream, accumulator, basis in zip(
            self.streams, self.accumulators, self.bases, strict=True
        ):
            rows = stream.layout.rows
            accumulator.add(
                feature.index_select(1, rows),
                gate.index_select(-2, rows),
                basis.weights[index] if stream.rank else (),
            )

    def propose(
        self, hidden_in: Tensor, full_hidden: Tensor, readouts: Mapping[str, Readout]
    ) -> tuple[AnchorProposal, ...]:
        proposals = []
        for stream, accumulator, basis in zip(
            self.streams, self.accumulators, self.bases, strict=True
        ):
            rows = stream.layout.rows
            query = Query(self.step, basis.coordinates[self.step])
            assert accumulator.residual is not None
            node = CacheNode(
                self.step, query.alpha, accumulator.residual, accumulator.banks
            )
            proposals.append(
                stream.runtime.observe_anchor(
                    query,
                    hidden_in.index_select(1, rows),
                    AnchorObservation(full_hidden.index_select(1, rows), node),
                    readouts.get(stream.layout.name),
                )
            )
        return tuple(proposals)

    def predict(self, hidden: Tensor) -> Tensor:
        packed = hidden.clone()
        for stream, basis in zip(self.streams, self.bases, strict=True):
            rows = stream.layout.rows
            output = stream.runtime.predict_skip(
                Query(self.step, basis.coordinates[self.step]),
                hidden.index_select(1, rows),
            )
            packed.index_copy_(1, rows, output.to(packed.dtype))
        return packed
