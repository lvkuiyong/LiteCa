# SPDX-FileCopyrightText: 2026 Mian-Heng Shan
# SPDX-License-Identifier: Apache-2.0
#
# Original method: LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration
# Repository: https://github.com/samynhn/LiteCa

"""Per-generation cache execution shared by inference backends."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import wraps
from inspect import signature
from threading import Lock
from typing import cast

import torch
from torch import Tensor

from liteca.bindings.model import (
    BlockBinding,
    BlockLayout,
    BlockOutput,
    FeatureTap,
    GateTap,
    ModelInputs,
    PackedScheduleAdapter,
    SingleScheduleAdapter,
)
from liteca.core.accumulation import ResidualAccumulator
from liteca.core.basis import build_basis
from liteca.core.precision import reference_basis
from liteca.core.runtime import AnchorProposal, AnchorUpdate, LiteCaRuntime
from liteca.core.types import AnchorObservation, CacheNode, Query
from liteca.errors import IntegrationNotImplementedError
from liteca.framework.assembly import Assembly
from liteca.framework.packed_streams import (
    PackedBasis,
    PackedStreamRuntime,
    PackedStreamStep,
    decompose_packed_basis,
    stream_ranks,
)
from liteca.schedules import (
    AnchorSteps,
    CacheDecision,
    DynamicSchedule,
    SchedulePolicy,
    ScheduleStep,
)


@dataclass
class _Branch:
    runtime: LiteCaRuntime | PackedStreamRuntime
    conditioning: tuple[Tensor, ...]
    layout_key: tuple


_Proposal = AnchorProposal | tuple[AnchorProposal, ...]
_Update = AnchorUpdate | tuple[AnchorUpdate, ...]


@dataclass
class _DenoiserForwardState:
    inputs: ModelInputs
    query: Query
    anchor: bool | None
    runtime: LiteCaRuntime | PackedStreamRuntime
    gate_weights: tuple[tuple[Tensor, ...], ...]
    stream_step: PackedStreamStep | None = None
    next_block: int = 0
    hidden_in: Tensor | None = None
    accumulator: ResidualAccumulator | None = None
    captured: int = 0
    live_gates: deque[Tensor] = field(default_factory=deque)
    proposal: _Proposal | None = None

    @property
    def capturing(self) -> bool:
        return self.accumulator is not None or (
            self.stream_step is not None and bool(self.stream_step.accumulators)
        )


class DenoisingRegion:
    def __init__(self, assembly: Assembly):
        self.adapter = assembly.adapter
        self.packed_adapter = (
            self.adapter if isinstance(self.adapter, PackedScheduleAdapter) else None
        )
        self.config = assembly.config
        self._model_cache_dtype = (
            self.adapter.model.dtype if self.config.cache_precision == "model" else None
        )
        self.schedule = assembly.schedule
        self._assembly = assembly
        self.probe = (
            self.schedule.probe if isinstance(self.schedule, DynamicSchedule) else None
        )
        if self.probe is not None and self.probe.block_index >= len(
            self.adapter.blocks
        ):
            raise ValueError("schedule probe block index is outside the model region")
        self.lock = Lock()
        self.branch_context: ContextVar[str | None] = ContextVar(
            "liteca_branch", default=None
        )
        self.reset()

    def reset(self) -> None:
        self.branches: dict[str, _Branch] = {}
        self.seen: set[str] = set()
        self.active_branches: frozenset[str] | None = None
        self.proposals: dict[str, _Proposal] = {}
        self.gate_bases: dict[str, PackedBasis] = {}
        self.stream_bases: dict[str, dict[str, PackedBasis]] = {}
        self.forward_state: _DenoiserForwardState | None = None
        self.expected_step = 0
        self.schedule_ready = False
        self.schedule_policy: SchedulePolicy | None = None
        self.step_decision: bool | None = None
        self.last_anchor: int | None = None
        self.timesteps: Tensor | None = None
        self.sigmas: Tensor | None = None

    def begin(self, timesteps: Tensor, sigmas: Tensor | None) -> None:
        """Start observing a host schedule after its native initialization."""
        if self.schedule_ready:
            raise RuntimeError("reset LiteCa before starting another schedule")
        if isinstance(self.schedule, AnchorSteps):
            self.schedule.validate_length(len(timesteps))
        if isinstance(self.schedule, DynamicSchedule):
            self.schedule_policy = self.schedule.create_policy()
            if not callable(self.schedule_policy):
                raise TypeError("schedule factory must return a callable")
        self.timesteps = timesteps
        self.sigmas = sigmas
        self.schedule_ready = True

    def schedule_timesteps(self) -> Tensor:
        if self.timesteps is None:
            raise RuntimeError(
                "initialize the scheduler timesteps before LiteCa inference"
            )
        return self.timesteps

    def _branch_for(self, inputs: ModelInputs) -> tuple[str, _Branch]:
        name = self.branch_context.get()
        if name is None and self.adapter.branches == ("cond",):
            name = "cond"
        if name not in self.adapter.branches or name in self.seen:
            raise IntegrationNotImplementedError(
                "LiteCa requires one denoiser call per scheduler step "
                "and declared CFG branch"
            )
        if self.active_branches is not None and name not in self.active_branches:
            raise IntegrationNotImplementedError(
                "LiteCa requires a fixed set of CFG branches during generation"
            )
        branch = self.branches.get(name)
        if branch is None:
            branch = _Branch(
                self._create_runtime(inputs),
                tuple(value.detach().clone() for value in inputs.conditioning),
                inputs.layout_key,
            )
            self.branches[name] = branch
        elif (
            branch.layout_key != inputs.layout_key
            or len(branch.conditioning) != len(inputs.conditioning)
            or any(
                not torch.equal(current, initial)
                for current, initial in zip(inputs.conditioning, branch.conditioning)
            )
        ):
            raise IntegrationNotImplementedError(
                "LiteCa requires fixed conditioning per branch during generation"
            )
        return name, branch

    def _create_runtime(
        self, inputs: ModelInputs
    ) -> LiteCaRuntime | PackedStreamRuntime:
        if self.packed_adapter is not None and self.config.rank_scope == "per_stream":
            layouts = self.packed_adapter.stream_layouts(inputs)
            if (
                tuple(layout.name for layout in layouts)
                != self.packed_adapter.stream_names
            ):
                raise RuntimeError(
                    "packed stream layouts must match the declared streams"
                )
            return PackedStreamRuntime.create(self._assembly, layouts)
        return self._assembly.create_runtime()

    def _decompose_low_rank_gates(self, inputs: ModelInputs) -> PackedBasis:
        """Decompose gate trajectories into coordinates and module weights."""
        timesteps = self.schedule_timesteps()
        if not self.config.gate_rank:
            coordinates = inputs.latent.new_empty(
                (len(timesteps), 0), dtype=self._model_cache_dtype
            )
            return PackedBasis(coordinates, ())

        if self.packed_adapter is not None:
            return decompose_packed_basis(
                self.packed_adapter.gate_tables(timesteps),
                (self.config.gate_rank,),
                self.config,
                self._model_cache_dtype or torch.float32,
            )[0]

        adapter = cast(SingleScheduleAdapter, self.adapter)
        table = adapter.gate_table(timesteps, inputs)
        if len(table) != len(self.adapter.features):
            raise RuntimeError("gate table and feature capture layout disagree")
        dtype = self._model_cache_dtype
        if self.adapter.reference_precision:
            coordinates, weights = reference_basis(
                table,
                self.config.gate_rank,
                self.adapter.reference_precision,
                getattr(self.adapter, "gate_order", None),
            )
            if dtype is None:
                return PackedBasis(coordinates, weights)
            return PackedBasis(
                coordinates.to(dtype),
                tuple(
                    tuple(weight.to(dtype) for weight in module_weights)
                    for module_weights in weights
                ),
            )

        basis = build_basis(
            table,
            gate_rank=self.config.gate_rank,
            rank_scope=self.config.rank_scope,
            stream_ids=(self.adapter.stream,) * len(table),
        )
        dtype = dtype or torch.float32
        return PackedBasis(
            basis.coordinates.to(dtype),
            tuple(tuple(weight.to(dtype).unbind(0)) for weight in basis.module_weights),
        )

    def _prepare_stream_step(
        self, runtime: PackedStreamRuntime, key: str, step: int
    ) -> PackedStreamStep:
        assert self.packed_adapter is not None
        bases = self.stream_bases.get(key)
        if bases is None:
            names = self.packed_adapter.stream_names
            ranks = stream_ranks(names, self.config)
            timesteps = self.schedule_timesteps()
            dtype = self._model_cache_dtype or torch.float32
            if any(ranks):
                groups = decompose_packed_basis(
                    self.packed_adapter.gate_tables(timesteps),
                    ranks,
                    self.config,
                    dtype,
                )
            else:
                empty = PackedBasis(
                    timesteps.new_empty((len(timesteps), 0), dtype=dtype), ()
                )
                groups = (empty,) * len(names)
            bases = dict(zip(names, groups, strict=True))
            self.stream_bases[key] = bases
        return runtime.for_step(step, bases, self._model_cache_dtype)

    def _decide_anchor(
        self,
        inputs: ModelInputs,
        step: int,
        feature: Tensor,
        *,
        region_input: Tensor | None = None,
        embedding: Tensor | None = None,
    ) -> bool:
        if self.schedule_policy is None or self.step_decision is not None:
            raise RuntimeError("expected one host schedule decision for this step")
        sigmas = self.sigmas
        timesteps = self.schedule_timesteps()
        decision = self.schedule_policy(
            ScheduleStep(
                step=step,
                num_steps=len(timesteps),
                timestep=timesteps[step].detach(),
                sigma=None if sigmas is None else sigmas[step].detach(),
                last_anchor=self.last_anchor,
                latent=inputs.latent.detach(),
                feature=feature.detach(),
                region_input=None if region_input is None else region_input.detach(),
                embedding=None if embedding is None else embedding.detach(),
            )
        )
        if not isinstance(decision, CacheDecision):
            raise TypeError("host schedule must return a CacheDecision")
        if step == 0 and decision is CacheDecision.SKIP:
            raise ValueError("the host schedule must use FULL on step 0")
        self.step_decision = decision is CacheDecision.FULL
        return self.step_decision

    def _step_anchor(self, name: str, inputs: ModelInputs, step: int) -> bool | None:
        if not isinstance(self.schedule, DynamicSchedule):
            return self.schedule.is_anchor(step)
        if self.step_decision is not None:
            return self.step_decision
        if name != "cond":
            raise IntegrationNotImplementedError(
                "dynamic schedule requires the cond forward before other CFG branches"
            )
        if self.schedule.probe.source == "latent":
            return self._decide_anchor(inputs, step, inputs.latent)
        return None

    def wrap_denoiser_forward(
        self, original_forward: Callable, step_index: Callable[[], int]
    ) -> Callable:
        bind = signature(original_forward).bind

        @wraps(original_forward)
        def wrapped(*args, **kwargs):
            if not self.lock.acquire(blocking=False):
                raise RuntimeError("reentrant LiteCa inference")
            try:
                if not self.schedule_ready:
                    raise RuntimeError(
                        "initialize the scheduler timesteps before LiteCa inference"
                    )
                if torch.is_grad_enabled() or self.adapter.model.training:
                    raise IntegrationNotImplementedError(
                        "LiteCa requires eval mode and inference without gradients"
                    )
                inputs = self.adapter.model_inputs(bind(*args, **kwargs).arguments)
                step = step_index()
                timesteps = self.schedule_timesteps()
                if step != self.expected_step or not 0 <= step < len(timesteps):
                    raise IntegrationNotImplementedError(
                        "LiteCa requires one denoiser call per scheduler step, "
                        "starting at step zero"
                    )
                if self.packed_adapter is None:
                    adapter = cast(SingleScheduleAdapter, self.adapter)
                    timestep = adapter.to_model_timestep(
                        timesteps[step : step + 1], inputs
                    )
                    if not torch.equal(inputs.timestep, timestep):
                        raise IntegrationNotImplementedError(
                            "denoiser timestep does not match the scheduler"
                        )
                else:
                    self.packed_adapter.validate_timesteps(
                        inputs, timesteps[step], step
                    )
                name, branch = self._branch_for(inputs)
                basis_key = (
                    self.adapter.branches[0] if self.adapter.shared_gate_basis else name
                )
                stream_step = None
                if isinstance(branch.runtime, PackedStreamRuntime):
                    stream_step = self._prepare_stream_step(
                        branch.runtime, basis_key, step
                    )
                    query = Query(step, inputs.latent.new_empty((0,)))
                    weights = ()
                else:
                    basis = self.gate_bases.get(basis_key)
                    if basis is None:
                        basis = self._decompose_low_rank_gates(inputs)
                        self.gate_bases[basis_key] = basis
                    query = Query(step, basis.coordinates[step])
                    weights = basis.weights
                forward_state = _DenoiserForwardState(
                    inputs=inputs,
                    query=query,
                    anchor=self._step_anchor(name, inputs, step),
                    runtime=branch.runtime,
                    gate_weights=weights,
                    stream_step=stream_step,
                )
                self.forward_state = forward_state
                result = original_forward(*args, **kwargs)
                if forward_state.next_block != len(self.adapter.blocks):
                    raise RuntimeError(
                        "native transformer did not execute the bound region"
                    )
                if forward_state.anchor is None:
                    raise RuntimeError(
                        "denoiser did not reach the configured schedule probe"
                    )
                if forward_state.anchor:
                    if forward_state.proposal is None:
                        raise RuntimeError("missing LiteCa anchor proposal")
                    self.proposals[name] = forward_state.proposal
                self.seen.add(name)
                return result
            except BaseException:
                self.reset()
                raise
            finally:
                self.forward_state = None
                self.lock.release()

        return wrapped

    def block(
        self, index: int, binding: BlockBinding, original_forward: Callable
    ) -> Callable:
        bind = signature(original_forward).bind
        layout = binding.layout

        @wraps(original_forward)
        def wrapped(*args, **kwargs):
            forward_state = self.forward_state
            if forward_state is None:
                return original_forward(*args, **kwargs)
            if index != forward_state.next_block:
                raise RuntimeError("unexpected order of LiteCa region blocks")
            forward_state.next_block += 1
            inputs = bind(*args, **kwargs).arguments
            text_tokens = forward_state.inputs.text_tokens
            probe = self.probe if forward_state.anchor is None else None
            if index == 0:
                forward_state.hidden_in = layout.anchor_input(inputs, text_tokens)

            if (
                probe is not None
                and index == probe.block_index
                and probe.source == "block_input"
            ):
                self._decide_from_block(
                    forward_state,
                    layout.input_hidden(inputs, text_tokens),
                    inputs.get(layout.embedding_arg),
                )

            if (
                index == 0
                and forward_state.anchor is not False
                and (forward_state.gate_weights or self.adapter.base_gates)
            ):
                hidden = forward_state.hidden_in
                assert hidden is not None
                if forward_state.stream_step is not None:
                    forward_state.stream_step.begin_anchor(hidden)
                else:
                    forward_state.accumulator = ResidualAccumulator(
                        hidden,
                        self.config.gate_rank,
                        accumulate_residual=bool(self.adapter.base_gates),
                        residual_dtype=self._model_cache_dtype or hidden.dtype,
                        native_banks=self.adapter.reference_precision is not None,
                        bank_dtype=self._model_cache_dtype,
                    )

            last = index == len(self.adapter.blocks) - 1
            if forward_state.anchor is False:
                return self._skip_block(forward_state, layout, inputs, last)

            output = original_forward(*args, **kwargs)
            if (
                probe is not None
                and index == probe.block_index
                and probe.source == "block_output"
            ):
                observed = layout.output_hidden(output, text_tokens)
                self._decide_from_block(
                    forward_state, observed, inputs.get(layout.embedding_arg)
                )
                if forward_state.anchor is False:
                    # Preserve the probe's output for the already executed prefix.
                    return (
                        self._skip_block(forward_state, layout, inputs, True)
                        if last
                        else output
                    )
            if last:
                full_hidden = layout.output_hidden(output, text_tokens)
                self._prepare_anchor(forward_state, full_hidden, inputs)
            return output

        return wrapped

    def _decide_from_block(
        self,
        state: _DenoiserForwardState,
        feature: Tensor,
        embedding: object,
    ) -> None:
        state.anchor = self._decide_anchor(
            state.inputs,
            state.query.step,
            feature,
            region_input=state.hidden_in,
            embedding=embedding if isinstance(embedding, Tensor) else None,
        )
        if not state.anchor:
            state.accumulator = None
            if state.stream_step is not None:
                state.stream_step.accumulators = ()
            state.live_gates.clear()

    def _skip_block(
        self,
        state: _DenoiserForwardState,
        layout: BlockLayout,
        inputs: Mapping[str, object],
        last: bool,
    ) -> BlockOutput:
        prediction = None
        if last:
            if state.hidden_in is None:
                raise RuntimeError("missing LiteCa region input")
            if state.stream_step is not None:
                prediction = state.stream_step.predict(state.hidden_in)
            else:
                runtime = cast(LiteCaRuntime, state.runtime)
                prediction = runtime.predict_skip(state.query, state.hidden_in)
        return layout.skip_output(inputs, state.inputs.text_tokens, prediction)

    def _prepare_anchor(
        self,
        forward_state: _DenoiserForwardState,
        full_hidden: Tensor,
        block_inputs: Mapping[str, object],
    ) -> None:
        expected = len(self.adapter.features) if forward_state.capturing else 0
        if forward_state.captured != expected or forward_state.live_gates:
            raise RuntimeError("LiteCa did not capture all expected features")
        if forward_state.hidden_in is None:
            raise RuntimeError("missing LiteCa region input")
        if forward_state.stream_step is not None:
            assert self.packed_adapter is not None
            readouts = self.packed_adapter.stream_readouts(
                block_inputs, forward_state.inputs
            )
            forward_state.proposal = forward_state.stream_step.propose(
                forward_state.hidden_in, full_hidden, readouts
            )
            return

        accumulator = forward_state.accumulator
        residual = None if accumulator is None else accumulator.residual
        if residual is None:
            image = forward_state.hidden_in
            dtype = self._model_cache_dtype
            if dtype is None and self.adapter.reference_precision is None:
                dtype = torch.float32
            residual = full_hidden.to(dtype) - image.to(dtype)
        banks = () if accumulator is None else accumulator.banks
        node = CacheNode(
            forward_state.query.step, forward_state.query.alpha, residual, banks
        )
        observation = AnchorObservation(full_hidden, node)
        runtime = cast(LiteCaRuntime, forward_state.runtime)
        forward_state.proposal = runtime.observe_anchor(
            forward_state.query,
            forward_state.hidden_in,
            observation,
            self.adapter.readout(block_inputs, model_inputs=forward_state.inputs),
        )

    def feature(self, index: int, tap: FeatureTap) -> Callable:
        def observe(_module, _args, output):
            forward_state = self.forward_state
            if (
                forward_state is not None
                and forward_state.anchor is not False
                and forward_state.capturing
            ):
                if index != forward_state.captured:
                    raise RuntimeError("unexpected order of LiteCa feature captures")
                feature = tap.select(output, forward_state.inputs.text_tokens)
                if forward_state.stream_step is not None:
                    if not forward_state.live_gates:
                        raise RuntimeError(
                            "missing native gate for packed LiteCa feature"
                        )
                    forward_state.stream_step.add(
                        feature, forward_state.live_gates.popleft(), index
                    )
                else:
                    accumulator = forward_state.accumulator
                    assert accumulator is not None
                    weights = forward_state.gate_weights
                    feature_weights = tap.select_weights(
                        weights[index] if weights else (), forward_state.inputs
                    )
                    if self.adapter.base_gates:
                        if not forward_state.live_gates:
                            raise RuntimeError("missing native gate for LiteCa feature")
                        accumulator.add(
                            feature, forward_state.live_gates.popleft(), feature_weights
                        )
                    else:
                        accumulator.add_banks(feature, feature_weights)
                forward_state.captured += 1

        return observe

    def gate(self, tap: GateTap) -> Callable:
        def observe(_module, _args, output):
            forward_state = self.forward_state
            if (
                forward_state is not None
                and forward_state.anchor is not False
                and forward_state.capturing
            ):
                if forward_state.live_gates:
                    raise RuntimeError("previous LiteCa gates were not consumed")
                forward_state.live_gates.extend(
                    tap.select(output, forward_state.inputs)
                )

        return observe

    def prepare_step(self) -> tuple[tuple[str, ...], tuple[_Update, ...]]:
        """Resolve proposals on old history before the host commits a step."""
        self.validate_branches()
        names = tuple(name for name in self.adapter.branches if name in self.seen)
        return names, self._resolve_updates(names) if self.proposals else ()

    def validate_branches(self) -> None:
        if "cond" not in self.seen or (
            self.active_branches is not None and self.seen != self.active_branches
        ):
            raise IntegrationNotImplementedError(
                "scheduler step is missing a LiteCa CFG branch"
            )

    def commit_step(
        self, prepared: tuple[tuple[str, ...], tuple[_Update, ...]]
    ) -> None:
        """Publish new history after the native sampler advances successfully."""
        names, updates = prepared
        if updates:
            for name, update in zip(names, updates, strict=True):
                runtime = self.branches[name].runtime
                if isinstance(runtime, PackedStreamRuntime):
                    runtime.commit(cast(tuple[AnchorUpdate, ...], update))
                else:
                    runtime.commit(cast(AnchorUpdate, update))
        if self.proposals:
            self.last_anchor = self.expected_step
        self.step_decision = None
        self.expected_step += 1
        self.active_branches = frozenset(self.seen)
        self.seen.clear()
        self.proposals.clear()
        if self.expected_step == len(self.schedule_timesteps()):
            self.reset()

    def _resolve_updates(self, names: tuple[str, ...]) -> tuple[_Update, ...]:
        first = self.branches[names[0]].runtime
        if isinstance(first, PackedStreamRuntime):
            return tuple(
                cast(PackedStreamRuntime, self.branches[name].runtime).resolve(
                    cast(tuple[AnchorProposal, ...], self.proposals[name])
                )
                for name in names
            )

        proposals = tuple(cast(AnchorProposal, self.proposals[name]) for name in names)
        if self.adapter.shared_gate_basis:
            return first.resolve_anchors(proposals)
        return tuple(
            cast(LiteCaRuntime, self.branches[name].runtime).resolve_anchors(
                (proposal,)
            )[0]
            for name, proposal in zip(names, proposals, strict=True)
        )
