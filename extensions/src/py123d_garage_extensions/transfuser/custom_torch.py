# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""
Custom torch kernels of the TransFuser BEV encoder: the latent BEV stem once per batch, the fusion attention's QKV in
one GEMM.
"""

from __future__ import annotations

from collections.abc import Callable

import jaxtyping as jt
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from py123d_garage.policy.transfuser.bev_encoder import (
    fusion_self_attention,
    stage_on_identical_samples,
)
from py123d_garage_extensions.registry import kernel


@kernel(stage_on_identical_samples, supports=lambda stage, single, batch: batch > 1 or "one sample")
def stage_once(stage: Callable[[Tensor], Tensor], single: Tensor, batch: int) -> Tensor:
    """
    Runs the stage on the one sample and expands its output to the batch: the same outputs and gradients as running
    it on the copies, at one sample's compute; BatchNorm's running variance then counts one sample.

    Args:
        stage: the blocks to run.
        single: the one sample.
        batch: the batch size.

    Returns:
        the stage's output for every copy, contiguous in the output's memory format.
    """
    output = stage(single)
    memory_format = (
        torch.channels_last if output.is_contiguous(memory_format=torch.channels_last) else torch.contiguous_format
    )
    return output.expand(batch, *output.shape[1:]).contiguous(memory_format=memory_format)


@kernel(fusion_self_attention, supports=lambda x, *_args, **_kwargs: x.is_cuda or "needs CUDA")
def fusion_self_attention_fused_qkv(
    x: jt.Float[Tensor, "batch tokens channels"],
    key: nn.Linear,
    query: nn.Linear,
    value: nn.Linear,
    n_head: int,
    dropout_p: float,
) -> jt.Float[Tensor, "batch tokens channels"]:
    """
    The fusion attention with the key, query and value projections as one GEMM over their stacked weights.

    Args:
        x: the tokens.
        key: the key projection.
        query: the query projection.
        value: the value projection.
        n_head: number of attention heads.
        dropout_p: attention dropout probability.

    Returns:
        the attention output, heads concatenated, before the output projection.
    """
    b, t, c = x.size()
    # The stack costs 3 c^2 elements per step; the weights stay in their modules.
    weight = torch.cat([key.weight, query.weight, value.weight])
    bias = torch.cat([key.bias, query.bias, value.bias])
    kqv = F.linear(x, weight, bias).view(b, t, 3, n_head, c // n_head).permute(2, 0, 3, 1, 4)
    k, q, v = kqv.unbind(0)
    y = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=dropout_p, is_causal=False)
    return y.transpose(1, 2).contiguous().view(b, t, c)
