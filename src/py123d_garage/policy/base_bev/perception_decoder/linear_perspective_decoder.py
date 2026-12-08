# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""The linear perspective head: every image token predicts the output values of its own patch."""

from __future__ import annotations

from typing import cast

import jaxtyping as jt
import torch
import torch.nn.functional as F
from torch import nn
from typing_extensions import override

from py123d_garage.config.schema.policy.base_bev_config import BevPolicyConfig
from py123d_garage.policy.base_bev.perception_decoder.perspective_decoder import PerspectiveDecoder


class LinearPerspectiveDecoder(PerspectiveDecoder):
    """
    One linear layer from an image token to the output values of its patch, as SimMIM predicts pixels (Xie et al.
    2022): patch_size x patch_size values per output channel, the patches laid side by side.

    The layer sees one token at a time, so what it predicts must be in that token. The BEV lifting samples single
    tokens, and a convolutional head would mend a weak token from its neighbours in weights that go with the head.
    """

    def __init__(self, config: BevPolicyConfig, in_channels: int, out_channels: int, patch_size: int, modality: str):
        """
        Initializes the linear layer.

        Args:
            config: the policy's config.
            in_channels: feature channels of the input feature grid.
            out_channels: channels of the output map.
            patch_size: side of a token's patch in input pixels, the feature grid's stride.
            modality: "semantic" or "depth".
        """
        super().__init__(config, modality)
        self._out_channels = out_channels
        self._patch_size = patch_size
        self.patch_values = nn.Linear(in_channels, out_channels * patch_size * patch_size)

    @override
    def forward(
        self,
        image_feature_grid: jt.Float[torch.Tensor, "batch channels height width"],
    ) -> jt.Float[torch.Tensor, "batch ..."]:
        """
        Predicts every token's patch and lays the patches out as the output map.

        Args:
            image_feature_grid: one camera row's image feature grid from the encoder.

        Returns:
            class logits per pixel for "semantic", or one depth in meters per pixel for "depth", at the output size.
        """
        batch, _, grid_height, grid_width = image_feature_grid.shape
        patch = self._patch_size
        values = self.patch_values(image_feature_grid.permute(0, 2, 3, 1))
        values = values.view(batch, grid_height, grid_width, self._out_channels, patch, patch)
        x = values.permute(0, 3, 1, 4, 2, 5).reshape(batch, self._out_channels, grid_height * patch, grid_width * patch)
        # The encoder may read the row at another size than the labels have, a ViT at whole patches.
        if x.shape[-2:] != self.output_size():
            x = cast(torch.Tensor, F.interpolate(x, size=self.output_size(), mode="bilinear"))  # pyright: ignore[reportUnknownMemberType]
        return self.finish(x)
