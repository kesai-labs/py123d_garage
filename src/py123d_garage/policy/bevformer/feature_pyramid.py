# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""The learned feature pyramid BEVFormer's queries sample: several image levels built from one ViT feature map."""

from __future__ import annotations

import jaxtyping as jt
import torch
from torch import nn
from typing_extensions import override


class SimpleFeaturePyramid(nn.Module):
    """
    ViTDet's simple feature pyramid (Li et al. 2022): one ViT feature map at 4x, 2x, 1x and 0.5x its resolution.
    """

    def __init__(self, channels: int, ceil_pool: bool) -> None:
        """
        Initializes the up-sampling paths; the halved channels follow ViTDet.

        Args:
            channels: channels of the ViT feature map.
            ceil_pool: round the coarsest level's size up instead of down.
        """
        super().__init__()  # pyright: ignore[reportUnknownMemberType]
        self.up4 = nn.Sequential(
            nn.ConvTranspose2d(channels, channels // 2, 2, stride=2),
            nn.GroupNorm(32, channels // 2),
            nn.GELU(),
            nn.ConvTranspose2d(channels // 2, channels // 4, 2, stride=2),
        )
        self.up2 = nn.ConvTranspose2d(channels, channels // 2, 2, stride=2)
        # Rounded up, an odd grid keeps its last row or column: 18 x 25 gives 9 x 13, not 9 x 12, whose cells sit up to
        # half a cell off the image the sampling assumes.
        self.down2 = nn.MaxPool2d(2, ceil_mode=ceil_pool)
        self.channels = [channels // 4, channels // 2, channels, channels]

    @override
    def forward(
        self,
        features: jt.Float[torch.Tensor, "batch channels height width"],
    ) -> list[torch.Tensor]:
        """
        Builds the pyramid, finest level first.

        Args:
            features: the ViT feature map.

        Returns:
            the levels at 4x, 2x, 1x and 0.5x the map's resolution.
        """
        return [self.up4(features), self.up2(features), features, self.down2(features)]
