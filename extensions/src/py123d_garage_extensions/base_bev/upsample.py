# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""The base BEV blocks' bilinear up-sample as two matrix products."""

from __future__ import annotations

import jaxtyping as jt
import torch
from torch import Tensor

from py123d_garage.policy.base_bev.blocks.upsample import bilinear_upsample
from py123d_garage_extensions.registry import kernel


def _bilinear_matrix(out_size: int, in_size: int, device: torch.device) -> jt.Float[Tensor, "out_size in_size"]:
    """
    Builds the weights of F.interpolate(mode="bilinear", align_corners=False) along one axis as a matrix.

    Args:
        out_size: output length of the axis.
        in_size: input length of the axis.
        device: device of the matrix.

    Returns:
        the [out_size, in_size] interpolation matrix, rows summing to one.
    """
    # PyTorch's source index is clamped into the input, so the edge outputs put all their weight on the edge pixel.
    source = ((torch.arange(out_size, device=device, dtype=torch.float64) + 0.5) * (in_size / out_size) - 0.5).clamp(
        0.0,
        in_size - 1,
    )
    inputs = torch.arange(in_size, device=device, dtype=torch.float64)
    distance = (source[:, None] - inputs[None, :]).abs()
    return torch.clamp(-distance + 1.0, min=0.0)


@kernel(bilinear_upsample, supports=lambda features, size: tuple(features.shape[2:]) != tuple(size) or "same size")
def bilinear_upsample_matmul(
    features: jt.Float[Tensor, "batch channels in_height in_width"],
    size: tuple[int, int],
) -> jt.Float[Tensor, "batch channels height width"]:
    """
    The bilinear up-sample written as two matrix products: the same values, and a backward without the scatter of
    F.interpolate's.

    Args:
        features: the map to resample.
        size: target height and width.

    Returns:
        the resampled map.
    """
    height_matrix = _bilinear_matrix(size[0], features.shape[2], features.device).to(features.dtype)
    width_matrix = _bilinear_matrix(size[1], features.shape[3], features.device).to(features.dtype)
    # F.interpolate keeps its input's dtype under autocast; the products would run an fp32 map in the autocast dtype
    # and round its values and gradient to it.
    with torch.autocast(device_type=features.device.type, enabled=False):
        if features.is_contiguous(memory_format=torch.channels_last) and not features.is_contiguous():
            # On the NHWC layout both products run on contiguous views, so neither side is transposed to NCHW.
            batch, channels, in_height, in_width = features.shape
            rows = features.permute(0, 2, 3, 1).reshape(batch * in_height, in_width, channels)
            over_width = torch.matmul(width_matrix, rows).reshape(batch, in_height, size[1] * channels)
            over_height = torch.matmul(height_matrix, over_width).reshape(batch, size[0], size[1], channels)
            return over_height.permute(0, 3, 1, 2)
        return height_matrix @ features @ width_matrix.T
