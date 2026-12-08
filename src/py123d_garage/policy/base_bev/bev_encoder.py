# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""The base of the BEV encoders: what the shared heads and the training callbacks read of a policy's encoder."""

from __future__ import annotations

from dataclasses import dataclass

import lightning as L
import torch
from torch import nn

from py123d_garage.policy.base_bev.blocks.top_down import TopDown


@dataclass(frozen=True)
class AttentionLayout:
    """
    The token stream of a BEV encoder's self-attention: every frame's grid of BEV cells, oldest first, then the
    registers, then the attention sinks.
    """

    # Rows and columns of one frame's BEV grid.
    grid: tuple[int, int]
    # Register tokens after the grids, which the planning decoder reads.
    num_registers: int
    # Tokens after the registers that nothing reads.
    num_attention_sinks: int = 0


@dataclass(frozen=True)
class BevEncoding:
    """What a BEV encoder hands the shared heads, per camera frame, oldest first and the current frame last."""

    # The BEV on the planning grid per frame: every frame's in the canvas forward when a BEV head supervises the past
    # frames (BevPolicyConfig.supervises_past_bev), in training and eval alike (the policy scores the past ones in
    # training only), else the current frame's alone. An encoder with one BEV for all frames refuses that option.
    bev_frames: list[torch.Tensor]
    # The last image feature level of every frame, views side by side; the current frame's alone in the streaming
    # forward.
    image_frames: list[torch.Tensor]
    # The registers after the last fusion layer; None without registers.
    registers: torch.Tensor | None = None
    # The last image feature level of every frame and view, (batch, frames, views, channels, height, width), which the
    # image DETR decoder reads; None in the streaming forward.
    frame_image_features: torch.Tensor | None = None

    @property
    def bev(self) -> torch.Tensor:
        """The current frame's BEV."""
        return self.bev_frames[-1]

    @property
    def image(self) -> torch.Tensor:
        """The current frame's image features."""
        return self.image_frames[-1]


class BaseBevEncoder(nn.Module):
    """Turns a policy's sensors into the BEV features, the image features and the registers the shared heads read."""

    # Channels of the image features the perspective and image DETR heads read.
    num_image_features: int
    # Channels of the BEV features the planning decoder reads.
    num_lidar_features: int
    # Channels of the registers the planning decoder reads; 0 without registers.
    num_register_features: int
    # Stride of the image features the perspective heads read, in input pixels.
    image_feature_stride: int
    # Up-sampling of the BEV features to the grid of the BEV semantic and CenterNet heads; None without those heads.
    top_down: TopDown | None

    def image_token_projections(self) -> list[nn.Module]:
        """
        The projections of the image feature levels to the token width, whose outputs the image token scale callback
        measures; none by default.

        Returns:
            one projection per level; empty for none.
        """
        return []

    def self_attention_layout(self) -> AttentionLayout | None:
        """
        The token stream of the encoder's self-attention blocks, which the attention statistics callback measures; None
        by default, for an encoder without them.

        Returns:
            the stream's grids and registers, or None.
        """
        return None

    def training_callbacks(self) -> list[L.Callback]:
        """
        The callbacks that watch this encoder's own parts during training, which the policy adds to its own; none by
        default.

        Returns:
            the callbacks; empty for none.
        """
        return []
