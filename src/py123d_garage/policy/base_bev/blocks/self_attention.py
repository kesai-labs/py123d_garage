# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""The self-attention over the BEV cells, pre-norm or post-norm, which the BEV encoders share."""

from __future__ import annotations

import jaxtyping as jt
import torch
import torch.nn.functional as F
from torch import nn
from typing_extensions import override

from py123d_garage.common.row_blocks import mark_row_blocks
from py123d_garage.policy.base_bev.blocks.transformer_decoder_layer import swiglu_feed_forward


class SelfAttentionBlock(nn.Module):
    """
    A self-attention and a feed-forward network on a residual stream; the position embedding goes to the queries and
    keys only. Three independent choices: pre_norm (each sublayer reads its LayerNorm of the stream and adds its
    output) or post-norm (a LayerNorm after each residual sum); qk_norm (a LayerNorm over each head's queries and
    keys); and the feed-forward network, a ReLU network of feedforward_channels or a SwiGLU of its parameter count.
    All three on is the planning decoder's layer, all three off the original post-norm block.
    """

    def __init__(
        self,
        embed_dims: int,
        num_heads: int,
        feedforward_channels: int,
        attention_dropout: float,
        feedforward_dropout: float,
        attention_weight_dropout: float | None = None,
        pre_norm: bool = True,
        qk_norm: bool = True,
        feedforward_activation: str = "swiglu",
    ) -> None:
        """
        Initializes the attention, the feed-forward network and their norms.

        Args:
            embed_dims: width of the stream.
            num_heads: attention heads.
            feedforward_channels: hidden width of the ReLU network whose parameter count the SwiGLU keeps.
            attention_dropout: dropout of the attention's output.
            feedforward_dropout: dropout in and after the feed-forward network.
            attention_weight_dropout: dropout of the attention weights; None takes attention_dropout.
            pre_norm: each sublayer reads a LayerNorm of the stream; False puts the LayerNorm after each residual sum.
            qk_norm: a LayerNorm over each head's queries and keys.
            feedforward_activation: "swiglu" or "relu".

        Raises:
            ValueError: when feedforward_activation is neither.
        """
        super().__init__()  # pyright: ignore[reportUnknownMemberType]
        weight_dropout = attention_dropout if attention_weight_dropout is None else attention_weight_dropout
        self.self_attention = nn.MultiheadAttention(embed_dims, num_heads, dropout=weight_dropout, batch_first=True)
        self.self_attention_dropout = nn.Dropout(attention_dropout)
        self.self_attention_norm = nn.LayerNorm(embed_dims)
        self.pre_norm = pre_norm
        head_dim = embed_dims // num_heads
        # Identities without qk_norm: modules either way, so a forward hook reads the queries and keys the softmax
        # sees.
        self.q_norm: nn.Module = nn.LayerNorm(head_dim) if qk_norm else nn.Identity()
        self.k_norm: nn.Module = nn.LayerNorm(head_dim) if qk_norm else nn.Identity()
        self.feedforward_norm = nn.LayerNorm(embed_dims)
        if feedforward_activation not in ("relu", "swiglu"):
            raise ValueError(f"feedforward_activation is 'relu' or 'swiglu', got {feedforward_activation!r}")
        self.swiglu = feedforward_activation == "swiglu"
        if self.swiglu:
            # Gate and value at 2/3 of the hidden width keep the ReLU network's parameter count.
            hidden = 2 * feedforward_channels // 3
            self.feedforward_in = nn.Linear(embed_dims, 2 * hidden)
            # Gate and value are two projections in one matrix, which Muon orthogonalizes one by one.
            mark_row_blocks(self.feedforward_in.weight, 2)
        else:
            hidden = feedforward_channels
            self.feedforward_in = nn.Linear(embed_dims, hidden)
        self.feedforward_out = nn.Linear(hidden, embed_dims)
        self.feedforward_dropout = feedforward_dropout
        self.feedforward_output_dropout = nn.Dropout(feedforward_dropout)

    @override
    def forward(
        self,
        stream: jt.Float[torch.Tensor, "batch tokens channels"],
        embedding: jt.Float[torch.Tensor, "batch tokens channels"],
    ) -> jt.Float[torch.Tensor, "batch tokens channels"]:
        """
        Updates the stream once.

        Args:
            stream: the residual stream of the tokens.
            embedding: each token's position embedding, added to the queries and keys; zeros for tokens without one.

        Returns:
            the updated stream.
        """
        if not self.pre_norm:
            attended = self._qk_norm_self_attention(stream + embedding, stream)
            stream = self.self_attention_norm(stream + self.self_attention_dropout(attended))
            return self.feedforward_norm(stream + self.feedforward_output_dropout(self._feed_forward(stream)))
        normalized = self.self_attention_norm(stream)
        stream = stream + self.self_attention_dropout(self._qk_norm_self_attention(normalized + embedding, normalized))
        return stream + self.feedforward_output_dropout(self._feed_forward(self.feedforward_norm(stream)))

    def _feed_forward(
        self,
        tokens: jt.Float[torch.Tensor, "batch tokens channels"],
    ) -> jt.Float[torch.Tensor, "batch tokens channels"]:
        """
        The feed-forward network, a SwiGLU or a ReLU network, without the dropout of its output.

        Args:
            tokens: the tokens the network reads.

        Returns:
            the network's output.
        """
        if not self.swiglu:
            hidden = F.dropout(F.relu(self.feedforward_in(tokens)), self.feedforward_dropout, self.training)
            return self.feedforward_out(hidden)
        return swiglu_feed_forward(
            tokens,
            self.feedforward_in.weight,
            self.feedforward_in.bias,
            self.feedforward_out.weight,
            self.feedforward_out.bias,
            self.feedforward_dropout if self.training else 0.0,
        )

    def _qk_norm_self_attention(
        self,
        positioned: jt.Float[torch.Tensor, "batch tokens channels"],
        values: jt.Float[torch.Tensor, "batch tokens channels"],
    ) -> jt.Float[torch.Tensor, "batch tokens channels"]:
        """
        Self-attention with each head's queries and keys normalized, the queries and keys from the positioned tokens.

        Args:
            positioned: the normalized tokens plus their position embedding, for the queries and the keys.
            values: the normalized tokens, for the values.

        Returns:
            the attention output, projected back to the stream's width.
        """
        attention = self.self_attention
        batch, num_tokens, embed_dims = values.shape
        num_heads = attention.num_heads
        weight, bias = attention.in_proj_weight, attention.in_proj_bias
        query, key = F.linear(positioned, weight[: 2 * embed_dims], bias[: 2 * embed_dims]).chunk(2, dim=-1)
        value = F.linear(values, weight[2 * embed_dims :], bias[2 * embed_dims :])

        def heads(x: torch.Tensor) -> torch.Tensor:
            return x.view(batch, num_tokens, num_heads, embed_dims // num_heads).transpose(1, 2)

        out = F.scaled_dot_product_attention(
            self.q_norm(heads(query)),
            self.k_norm(heads(key)),
            heads(value),
            dropout_p=attention.dropout if self.training else 0.0,
        )
        out = out.transpose(1, 2).reshape(batch, num_tokens, embed_dims)
        return attention.out_proj(out)
