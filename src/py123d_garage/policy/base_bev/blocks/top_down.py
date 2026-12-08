# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""The small feature pyramid that takes the planning-grid BEV up to the resolution of the BEV heads."""

from __future__ import annotations

import jaxtyping as jt
import torch
from torch import nn
from typing_extensions import override

from py123d_garage.config.schema.policy.base_bev_config import BevPolicyConfig
from py123d_garage.policy.base_bev.blocks.upsample import BilinearUpsample


class TopDown(nn.Module):
    """A 1x1 projection, then two bilinear up-samplings each followed by a 3x3 convolution; an activation after each."""

    def __init__(self, config: BevPolicyConfig, in_channels: int, act_layer: type[nn.Module] = nn.SiLU) -> None:
        """
        Initializes the projection, the up-samplings and the convolutions.

        Args:
            config: BEV policy config; its BEV semantic config sets the channels and the head resolution.
            in_channels: channels of the planning-grid BEV features.
            act_layer: the activation after each convolution.
        """
        super().__init__()  # pyright: ignore[reportUnknownMemberType]
        bev = config.bev_semantic_config
        lidar = config.lidar_config
        self.upsample = BilinearUpsample(scale_factor=bev.bev_upsample_factor)
        self.upsample2 = BilinearUpsample(
            size=(
                lidar.bev_height_pixel // bev.bev_downsample_factor,
                lidar.bev_width_pixel // bev.bev_downsample_factor,
            ),
        )
        self.up_conv5 = nn.Conv2d(bev.bev_feature_channels, bev.bev_feature_channels, (3, 3), padding=1)
        self.up_conv4 = nn.Conv2d(bev.bev_feature_channels, bev.bev_feature_channels, (3, 3), padding=1)
        self.c5_conv = nn.Conv2d(in_channels, bev.bev_feature_channels, (1, 1))
        self.activation = act_layer()

    @override
    def forward(
        self,
        x: jt.Float[torch.Tensor, "batch channels height width"],
    ) -> jt.Float[torch.Tensor, "batch bev_channels up_height up_width"]:
        """
        Up-samples the BEV features to the BEV head resolution.

        Args:
            x: the planning-grid BEV features.

        Returns:
            the up-sampled and refined BEV feature grid at the BEV head resolution.
        """
        p5 = self.activation(self.c5_conv(x))
        p4 = self.activation(self.up_conv5(self.upsample(p5)))
        return self.activation(self.up_conv4(self.upsample2(p4)))
