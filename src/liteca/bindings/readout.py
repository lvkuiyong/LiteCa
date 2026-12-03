# SPDX-FileCopyrightText: 2026 Mian-Heng Shan
# SPDX-License-Identifier: Apache-2.0
#
# Original method: LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration
# Repository: https://github.com/samynhn/LiteCa

"""Shared TTC readout for a LayerNorm with a conditioning affine and projection."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class AdaptiveLayerNormReadout:
    norm: nn.Module
    projection: nn.Linear
    conditioning: Tensor
    reference_jvp: bool = False

    def evaluate(self, hidden: Tensor) -> Tensor:
        hidden_for_readout = hidden.to(self.projection.weight.dtype)
        return self.projection(self.norm(hidden_for_readout, self.conditioning))

    def jvp_at(self, full_hidden: Tensor, direction: Tensor) -> Tensor:
        # Use the native conditioning projection but linearize the float
        # readout, as in TTC. Bias and shift have zero directional derivative.
        scale, _ = self.norm.linear(
            self.norm.silu(self.conditioning).to(full_hidden.dtype)
        ).chunk(2, dim=-1)
        if self.reference_jvp and direction.dtype == torch.float32:
            hidden = full_hidden.float()
            centered = hidden - hidden.mean(-1, keepdim=True)
            sigma = torch.sqrt(
                (centered * centered).mean(-1, keepdim=True) + self.norm.norm.eps
            )
            normalized = centered / sigma
            derivative = (
                direction
                - direction.mean(-1, keepdim=True)
                - normalized * (normalized * direction).mean(-1, keepdim=True)
            ) / sigma
            return (
                derivative * (1 + scale.float())[:, None]
            ) @ self.projection.weight.float().T
        return layer_norm_readout_jvp(
            full_hidden, direction, self.norm.norm, scale[:, None], self.projection
        )


def layer_norm_readout_jvp(
    full_hidden: Tensor,
    direction: Tensor,
    norm: nn.LayerNorm,
    scale: Tensor,
    projection: nn.Linear,
) -> Tensor:
    dtype = direction.dtype
    hidden = full_hidden.to(dtype)
    centered = hidden - hidden.mean(dim=-1, keepdim=True)
    inverse_std = (centered.square().mean(dim=-1, keepdim=True) + norm.eps).rsqrt()
    normalized = centered * inverse_std
    tangent = direction - direction.mean(dim=-1, keepdim=True)
    tangent = (
        tangent - normalized * (normalized * direction).mean(dim=-1, keepdim=True)
    ) * inverse_std
    if norm.weight is not None:
        tangent = tangent * norm.weight.to(dtype)
    return torch.nn.functional.linear(
        tangent * (1 + scale.to(dtype)), projection.weight.to(dtype)
    )
