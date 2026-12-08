# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

from __future__ import annotations

from typing import cast

import jaxtyping as jt
import torch
import torch.nn.functional as F
from torch import nn
from typing_extensions import override

from py123d_garage.common.kernelizable import kernelizable
from py123d_garage.common.row_blocks import mark_row_blocks


def cross_attention_first_forward(
    layer: nn.TransformerDecoderLayer,
    tgt: jt.Float[torch.Tensor, "batch queries dim"],
    memory: jt.Float[torch.Tensor, "memory_batch tokens dim"],
    memory_mask: torch.Tensor | None,
    self_attention_mask: torch.Tensor | None = None,
    query_position: jt.Float[torch.Tensor, "position_batch queries dim"] | None = None,
) -> jt.Float[torch.Tensor, "batch queries dim"]:
    """
    A pre-norm decoder layer with the cross-attention before the self-attention, then the feed-forward network.

    Learned queries know nothing of the scene before they first read the memory, so a self-attention among them first
    is nearly idle; reading first lets every self-attention mix what the queries have seen.

    Args:
        layer: the pre-norm layer, whose norm2 and _mha_block, norm1 and _sa_block, norm3 and _ff_block it runs.
        tgt: the queries.
        memory: the tokens the queries read.
        memory_mask: the cross-attention mask; None for none.
        self_attention_mask: the mask the layer's own self-attention block takes; None for none.
        query_position: the queries' position embedding, re-added in every layer to the cross-attention's queries and
            the self-attention's queries and keys, as DETR's query_pos; None for none. Needs a CrossAttentionDecoderLayer.

    Returns:
        the updated queries.
    """
    assert layer.norm_first, "the cross-attention-first order is the pre-norm layer's"
    if query_position is None:
        x = tgt + layer._mha_block(layer.norm2(tgt), memory, memory_mask, None)  # pyright: ignore[reportPrivateUsage]
        x = x + layer._sa_block(layer.norm1(x), self_attention_mask, None)  # pyright: ignore[reportPrivateUsage]
    else:
        assert isinstance(layer, CrossAttentionDecoderLayer)
        x = tgt + layer._mha_block(layer.norm2(tgt), memory, memory_mask, None, position=query_position)  # pyright: ignore[reportPrivateUsage]
        x = x + layer._sa_block(layer.norm1(x), self_attention_mask, None, position=query_position)  # pyright: ignore[reportPrivateUsage]
    return x + layer._ff_block(layer.norm3(x))  # pyright: ignore[reportPrivateUsage]


class CrossAttentionDecoderLayer(nn.TransformerDecoderLayer):
    """
    Pre-norm transformer decoder layer with per-head query and key norms, and a SwiGLU feed-forward; its
    forward reads the memory before the queries attend to each other.
    """

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        attention_dropout: float | None = None,
        feedforward_dropout: float | None = None,
    ) -> None:
        """
        Initializes the layer with its query and key norms and SwiGLU projections.

        Args:
            d_model: width of the queries and the memory.
            nhead: attention heads of both attention blocks.
            dim_feedforward: hidden width of the ReLU network whose parameter count the SwiGLU keeps; torch's default.
            dropout: dropout of each block's output before the residual, and of the attention weights and inside the
                feed-forward network unless those are given; torch's default.
            attention_dropout: dropout of the attention weights of both attention blocks; None takes dropout.
            feedforward_dropout: dropout inside the feed-forward network; None takes dropout.
        """
        super().__init__(  # pyright: ignore[reportUnknownMemberType]
            d_model,
            nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        if attention_dropout is not None:
            self.self_attn.dropout = attention_dropout
            self.multihead_attn.dropout = attention_dropout
        if feedforward_dropout is not None:
            self.dropout.p = feedforward_dropout
        head_dim = d_model // nhead
        self.self_q_norm = nn.LayerNorm(head_dim)
        self.self_k_norm = nn.LayerNorm(head_dim)
        self.cross_q_norm = nn.LayerNorm(head_dim)
        self.cross_k_norm = nn.LayerNorm(head_dim)
        hidden_dim = 2 * self.linear1.out_features // 3
        self.linear1 = nn.Linear(d_model, 2 * hidden_dim)
        # The SwiGLU's gate and value projections.
        mark_row_blocks(self.linear1.weight, 2)
        self.linear2 = nn.Linear(hidden_dim, d_model)

    @override
    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: torch.Tensor | None = None,
        memory_mask: torch.Tensor | None = None,
        tgt_key_padding_mask: torch.Tensor | None = None,
        memory_key_padding_mask: torch.Tensor | None = None,
        tgt_is_causal: bool = False,
        memory_is_causal: bool = False,
        query_position: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Runs the layer: cross-attention, self-attention, then the feed-forward network. The flow decoder runs the blocks
        itself, self-attention first.

        Args:
            tgt: the queries.
            memory: the tokens the queries read.
            tgt_mask: the self-attention mask, True where a query may attend to another (scaled_dot_product_attention's
                convention), (queries, queries) or (batch, 1, queries, queries); None for none.
            memory_mask: the cross-attention mask; None for none.
            tgt_key_padding_mask: unsupported, None.
            memory_key_padding_mask: unsupported, None.
            tgt_is_causal: unsupported, False.
            memory_is_causal: unsupported, False.
            query_position: the queries' position embedding, re-added to the attentions' queries and the
                self-attention's keys; None for none.

        Returns:
            the updated queries.
        """
        return cross_attention_first_forward(self, tgt, memory, memory_mask, tgt_mask, query_position)

    @override
    def _sa_block(
        self,
        x: jt.Float[torch.Tensor, "batch queries dim"],
        attn_mask: jt.Bool[torch.Tensor, "*mask_batch queries queries"] | None,
        key_padding_mask: torch.Tensor | None,
        is_causal: bool = False,
        dropout: bool = True,
        position: jt.Float[torch.Tensor, "position_batch queries dim"] | None = None,
    ) -> jt.Float[torch.Tensor, "batch queries dim"]:
        """
        Self-attention with normalized queries and keys, the queries' position embedding on the queries and keys; dropout
        False leaves the residual dropout to the caller.
        """
        assert key_padding_mask is None
        assert not is_causal
        out = qk_norm_attention(
            self.self_attn,
            self.self_q_norm,
            self.self_k_norm,
            x,
            x,
            attn_mask,
            position,
        )
        return self.dropout1(out) if dropout else out

    @override
    def _mha_block(
        self,
        x: jt.Float[torch.Tensor, "batch queries dim"],
        mem: jt.Float[torch.Tensor, "memory_batch tokens dim"],
        attn_mask: jt.Bool[torch.Tensor, "queries tokens"] | None,
        key_padding_mask: torch.Tensor | None,
        is_causal: bool = False,
        dropout: bool = True,
        position: jt.Float[torch.Tensor, "position_batch queries dim"] | None = None,
    ) -> jt.Float[torch.Tensor, "batch queries dim"]:
        """
        Cross-attention with normalized queries and keys, the queries' position embedding on the queries, where
        consecutive query rows may share one memory row; dropout False leaves the residual dropout to the caller.
        """
        assert key_padding_mask is None
        assert not is_causal
        batch, num_queries, dim = x.shape
        draws = batch // mem.shape[0]
        assert draws * mem.shape[0] == batch, f"{batch} query rows for {mem.shape[0]} memory rows"
        if draws > 1:
            # A sample's noise draws attend as one row of draws x queries, so its memory is projected once.
            x = x.reshape(mem.shape[0], draws * num_queries, dim)
            attn_mask = attn_mask.repeat(draws, 1) if attn_mask is not None else None
            if position is not None:
                position = position.expand(batch, -1, -1).reshape(mem.shape[0], draws * num_queries, dim)
        out = qk_norm_attention(
            self.multihead_attn,
            self.cross_q_norm,
            self.cross_k_norm,
            x,
            mem,
            attn_mask,
            position,
        )
        out = out.reshape(batch, num_queries, dim)
        return self.dropout2(out) if dropout else out

    @override
    def _ff_block(
        self,
        x: jt.Float[torch.Tensor, "batch queries dim"],
        dropout: bool = True,
    ) -> jt.Float[torch.Tensor, "batch queries dim"]:
        """SwiGLU feed-forward; dropout False leaves the residual dropout to the caller."""
        out = swiglu_feed_forward(
            x,
            self.linear1.weight,
            self.linear1.bias,
            self.linear2.weight,
            self.linear2.bias,
            self.dropout.p if self.training else 0.0,
        )
        return self.dropout3(out) if dropout else out


@kernelizable
def swiglu_feed_forward(
    x: jt.Float[torch.Tensor, "batch queries dim"],
    weight1: jt.Float[torch.Tensor, "two_hidden dim"],
    bias1: jt.Float[torch.Tensor, " two_hidden"],
    weight2: jt.Float[torch.Tensor, "dim hidden"],
    bias2: jt.Float[torch.Tensor, " dim"],
    dropout_p: float,
) -> jt.Float[torch.Tensor, "batch queries dim"]:
    """
    Runs a SwiGLU feed-forward: a gate and a value projection in one, silu(gate) * value with dropout, a projection back.

    Args:
        x: the queries.
        weight1: the stacked gate and value weights.
        bias1: the stacked gate and value biases.
        weight2: the weights of the projection back to the model width.
        bias2: its bias.
        dropout_p: dropout probability on the hidden rows; 0 in evaluation.

    Returns:
        the feed-forward output.
    """
    gate, value = F.linear(x, weight1, bias1).chunk(2, dim=-1)
    hidden = F.dropout(F.silu(gate) * value, dropout_p, training=dropout_p > 0.0)
    return F.linear(hidden, weight2, bias2)


@kernelizable
def qk_norm_attention(
    attention: nn.MultiheadAttention,
    q_norm: nn.LayerNorm,
    k_norm: nn.LayerNorm,
    query: jt.Float[torch.Tensor, "batch queries dim"],
    memory: jt.Float[torch.Tensor, "batch tokens dim"],
    attention_mask: jt.Bool[torch.Tensor, "*mask_batch queries tokens"] | None = None,
    position: jt.Float[torch.Tensor, "position_batch queries dim"] | None = None,
) -> jt.Float[torch.Tensor, "batch queries dim"]:
    """
    Runs multi-head attention with the per-head queries and keys normalized before the product.

    Args:
        attention: the batch-first block whose packed input projection and output projection are used.
        q_norm: norm over each head's queries.
        k_norm: norm over each head's keys.
        query: the queries.
        memory: the tokens attended to.
        attention_mask: True where a query may attend to a token; None lets every query attend to every token.
        position: the queries' position embedding, batch 1 or the queries' batch, added to the queries before their
            projection and, in self-attention (memory is query), to the keys, never to the values; None adds none.

    Returns:
        the attention output, projected back to the model width.
    """
    batch, num_queries, dim = query.shape
    num_heads = cast(int, attention.num_heads)
    dropout_p = attention.dropout if attention.training else 0.0

    def heads(x: torch.Tensor) -> torch.Tensor:
        """
        Splits the model width into heads.

        Args:
            x: tokens at the model width.

        Returns:
            the tokens per head, heads before tokens.
        """
        return x.view(batch, x.shape[1], num_heads, dim // num_heads).transpose(1, 2)

    # One projection GEMM per input instead of one per output.
    if query is memory:
        q, k, v = F.linear(query, attention.in_proj_weight, attention.in_proj_bias).chunk(3, dim=-1)
    else:
        q = F.linear(query, attention.in_proj_weight[:dim], attention.in_proj_bias[:dim])
        k, v = F.linear(memory, attention.in_proj_weight[dim:], attention.in_proj_bias[dim:]).chunk(2, dim=-1)
    if position is not None:
        q = q + F.linear(position, attention.in_proj_weight[:dim])
        if query is memory:
            k = k + F.linear(position, attention.in_proj_weight[dim : 2 * dim])
    q, k, v = q_norm(heads(q)), k_norm(heads(k)), heads(v)
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask, dropout_p=dropout_p)
    out = out.transpose(1, 2).reshape(batch, num_queries, dim)
    return attention.out_proj(out)
