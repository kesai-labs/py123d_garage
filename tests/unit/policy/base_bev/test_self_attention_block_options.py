# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI
"""The self-attention block's three choices are independent: norm placement, query and key norms, feed-forward."""

from __future__ import annotations

import itertools

import pytest
import torch
from torch import nn

from py123d_garage.policy.base_bev.blocks.self_attention import SelfAttentionBlock

_WIDTH = 64
_HIDDEN = 128


@pytest.mark.parametrize(
    ("pre_norm", "qk_norm", "activation"),
    list(itertools.product([False, True], [False, True], ["relu", "swiglu"])),
)
def test_every_combination_builds_and_trains(pre_norm: bool, qk_norm: bool, activation: str) -> None:
    torch.manual_seed(0)
    block = SelfAttentionBlock(_WIDTH, 4, _HIDDEN, 0.0, 0.0, None, pre_norm, qk_norm, activation)
    assert isinstance(block.q_norm, nn.LayerNorm) == qk_norm
    assert isinstance(block.k_norm, nn.LayerNorm) == qk_norm
    expected_in = 2 * (2 * _HIDDEN // 3) if activation == "swiglu" else _HIDDEN
    assert block.feedforward_in.out_features == expected_in

    stream = torch.randn(2, 5, _WIDTH)
    out = block(stream, torch.randn(2, 5, _WIDTH))
    assert out.shape == stream.shape
    assert torch.isfinite(out).all()
    # A post-norm block ends in its LayerNorm, a pre-norm block leaves the residual stream un-normalized.
    normalized = torch.allclose(out.mean(dim=-1), torch.zeros(2, 5), atol=1e-5)
    assert normalized == (not pre_norm)

    out.square().mean().backward()
    for parameter in block.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


def test_an_unknown_activation_raises() -> None:
    with pytest.raises(ValueError, match="feedforward_activation"):
        SelfAttentionBlock(_WIDTH, 4, _HIDDEN, 0.0, 0.0, None, True, True, "gelu")
