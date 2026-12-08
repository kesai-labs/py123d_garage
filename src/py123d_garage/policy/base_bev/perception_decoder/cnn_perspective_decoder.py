# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI
# Adapted from kesai-labs/lead (MIT License).

"""The convolutional perspective head: three convolution blocks with two bilinear up-samples between them."""

from __future__ import annotations

from typing import cast

import jaxtyping as jt
import torch
import torch.nn.functional as F
from torch import nn
from typing_extensions import override

from py123d_garage.common.config_help.import_string import import_class
from py123d_garage.config.schema.policy.base_bev_config import BevPolicyConfig
from py123d_garage.policy.base_bev.perception_decoder.perspective_decoder import PerspectiveDecoder


class CnnPerspectiveDecoder(PerspectiveDecoder):
    """Decodes a low resolution perspective grid to the semantic or depth auxiliary output with convolutions."""

    def __init__(self, config: BevPolicyConfig, in_channels: int, out_channels: int, modality: str):
        """
        Initializes the convolution blocks.

        Args:
            config: the policy's config.
            in_channels: feature channels of the input feature grid.
            out_channels: channels of the output map.
            modality: "semantic" or "depth".
        """
        super().__init__(config, modality)
        act_layer = import_class(config.head_activation, nn.Module)
        head = self._head
        self.deconv1 = nn.Sequential(
            nn.Conv2d(
                in_channels,
                head.deconv_channel_num_0,
                3,
                1,
                1,
            ),
            act_layer(),
            nn.Conv2d(
                head.deconv_channel_num_0,
                head.deconv_channel_num_1,
                3,
                1,
                1,
            ),
            act_layer(),
        )
        self.deconv2 = nn.Sequential(
            nn.Conv2d(
                head.deconv_channel_num_1,
                head.deconv_channel_num_2,
                3,
                1,
                1,
            ),
            act_layer(),
            nn.Conv2d(
                head.deconv_channel_num_2,
                head.deconv_channel_num_2,
                3,
                1,
                1,
            ),
            act_layer(),
        )
        self.deconv3 = nn.Sequential(
            nn.Conv2d(
                head.deconv_channel_num_2,
                head.deconv_channel_num_2,
                3,
                1,
                1,
            ),
            act_layer(),
            nn.Conv2d(
                head.deconv_channel_num_2,
                out_channels,
                3,
                1,
                1,
                bias=True,
            ),
        )

    @override
    def forward(
        self,
        image_feature_grid: jt.Float[torch.Tensor, "batch channels height width"],
    ) -> jt.Float[torch.Tensor, "batch ..."]:
        """
        Up-samples the image features to the perspective output.

        Args:
            image_feature_grid: one camera row's image feature grid from the encoder.

        Returns:
            class logits per pixel for "semantic", or one depth in meters per pixel for "depth", at the output size.
        """
        height, width = self.output_size()
        # Both up-samples are sized from the output, not from the encoder's stride: a stride of 32 gives the 8x then 4x
        # the head was written with, and a ViT's 14 or 16 lands on the same two resolutions.
        coarse = (height // self._head.deconv_scale_factor_0, width // self._head.deconv_scale_factor_0)
        x = self.deconv1(image_feature_grid)
        x = cast(torch.Tensor, F.interpolate(x, size=coarse, mode="bilinear"))  # pyright: ignore[reportUnknownMemberType]
        x = self.deconv2(x)
        x = cast(torch.Tensor, F.interpolate(x, size=(height, width), mode="bilinear"))  # pyright: ignore[reportUnknownMemberType]
        return self.finish(self.deconv3(x))
