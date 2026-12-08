# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""Bilinear up-sampling of feature maps, as a function and as a module."""

from __future__ import annotations

from typing import cast

import jaxtyping as jt
import torch
import torch.nn.functional as F
from torch import nn
from typing_extensions import override

from py123d_garage.common.kernelizable import kernelizable


@kernelizable
def bilinear_upsample(
    features: jt.Float[torch.Tensor, "batch channels in_height in_width"],
    size: tuple[int, int],
) -> jt.Float[torch.Tensor, "batch channels height width"]:
    """
    Resamples a feature map bilinearly to size, passing through when it already matches.

    Args:
        features: the map to resample.
        size: target height and width.

    Returns:
        the resampled map, or features unchanged.
    """
    if tuple(features.shape[2:]) == tuple(size):
        return features
    return cast(
        torch.Tensor,
        F.interpolate(features, size=tuple(size), mode="bilinear", align_corners=False),  # pyright: ignore[reportUnknownMemberType]
    )


class BilinearUpsample(nn.Module):
    """nn.Upsample(mode="bilinear", align_corners=False) through the kernelizable bilinear_upsample."""

    def __init__(self, size: tuple[int, int] | None = None, scale_factor: int | None = None) -> None:
        """
        Initializes the up-sample with its output size or its scale factor, one of the two.

        Args:
            size: output height and width.
            scale_factor: the factor both input dimensions grow by.
        """
        super().__init__()  # pyright: ignore[reportUnknownMemberType]
        assert (size is None) != (scale_factor is None), "give size or scale_factor"
        self.size = size
        self.scale_factor = scale_factor

    @override
    def forward(
        self,
        features: jt.Float[torch.Tensor, "batch channels in_height in_width"],
    ) -> jt.Float[torch.Tensor, "batch channels height width"]:
        """
        Up-samples the features.

        Args:
            features: the map to up-sample.

        Returns:
            the up-sampled map.
        """
        if self.size is not None:
            return bilinear_upsample(features, self.size)
        assert self.scale_factor is not None
        return bilinear_upsample(
            features,
            (features.shape[2] * self.scale_factor, features.shape[3] * self.scale_factor),
        )
