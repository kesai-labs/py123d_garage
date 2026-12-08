# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI
"""Decoder layers that read the memory before their queries attend to each other."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from py123d_garage.policy.base_bev.blocks.transformer_decoder_layer import CrossAttentionDecoderLayer


def _reference(layer: nn.TransformerDecoderLayer, tgt: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
    """Cross-attention, then self-attention, then the feed-forward network, each on its pre-norm."""
    x = tgt + layer._mha_block(layer.norm2(tgt), memory, None, None)  # pyright: ignore[reportPrivateUsage]
    x = x + layer._sa_block(layer.norm1(x), None, None)  # pyright: ignore[reportPrivateUsage]
    return x + layer._ff_block(layer.norm3(x))  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize(
    "layer",
    [CrossAttentionDecoderLayer(32, 4), CrossAttentionDecoderLayer(32, 4, dim_feedforward=64, dropout=0.0)],
)
def test_the_memory_is_read_before_the_self_attention(layer: nn.TransformerDecoderLayer) -> None:
    torch.manual_seed(0)
    layer.eval()
    tgt, memory = torch.randn(2, 5, 32), torch.randn(2, 7, 32)
    with torch.no_grad():
        torch.testing.assert_close(layer(tgt, memory), _reference(layer, tgt, memory))
        # The other order differs, so the test tells them apart.
        assert not torch.allclose(
            nn.TransformerDecoderLayer.forward(layer, tgt, memory),
            _reference(layer, tgt, memory),
        )
