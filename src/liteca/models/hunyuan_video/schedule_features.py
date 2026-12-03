# SPDX-FileCopyrightText: 2026 Mian-Heng Shan
# SPDX-License-Identifier: Apache-2.0
#
# Original method: LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration
# Repository: https://github.com/samynhn/LiteCa

"""Modulated block input used by the HunyuanVideo TeaCache policy."""

from torch import Tensor, nn


def read_modulated_input(
    transformer: nn.Module, hidden: Tensor, embedding: Tensor | None
) -> Tensor:
    if embedding is None:
        raise ValueError("HunyuanVideo modulation requires the block embedding")
    return transformer.transformer_blocks[0].norm1(hidden, emb=embedding)[0]
