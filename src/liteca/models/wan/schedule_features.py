# SPDX-FileCopyrightText: 2026 Mian-Heng Shan
# SPDX-License-Identifier: Apache-2.0
#
# Original method: LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration
# Repository: https://github.com/samynhn/LiteCa

"""Timestep signal used by the Wan 2.1 TeaCache policy."""

from torch import Tensor, nn


def read_timestep_embedding(transformer: nn.Module, timestep: Tensor) -> Tensor:
    embedder = transformer.condition_embedder
    projected = embedder.timesteps_proj(timestep.reshape(-1))
    dtype = next(embedder.time_embedder.parameters()).dtype
    return embedder.time_embedder(projected.to(dtype))
