# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""
Photometric augmentation of the stitched training camera batch: the traces image and video encoders leave in pixels.

Every encoder resamples, quantizes block transforms and so removes part of the sensor grain; a video encoder does it
with a strength that follows the motion and the frame's place between key frames. A policy can read that strength
as a cue, e.g. the grain of a past frame as the ego speed at that time. Each effect here therefore draws its strength
anew for every camera frame of a sample, so the traces of an encoder tell nothing about the scene.
"""

from __future__ import annotations

import math
from typing import cast

import jaxtyping as jt
import torch
from torch import Tensor
from torch.nn import functional as F

from py123d_garage.common.kernelizable import kernelizable

_BLOCK = 8
# The quantization tables of JPEG (ITU-T T.81, Annex K) for luma and chroma, in block order.
_LUMA_STEPS = (
    (16, 11, 10, 16, 24, 40, 51, 61),
    (12, 12, 14, 19, 26, 58, 60, 55),
    (14, 13, 16, 24, 40, 57, 69, 56),
    (14, 17, 22, 29, 51, 87, 80, 62),
    (18, 22, 37, 56, 68, 109, 103, 77),
    (24, 35, 55, 64, 81, 104, 113, 92),
    (49, 64, 78, 87, 103, 121, 120, 101),
    (72, 92, 95, 98, 112, 100, 103, 99),
)
_CHROMA_STEPS = (
    (17, 18, 24, 47, 99, 99, 99, 99),
    (18, 21, 26, 66, 99, 99, 99, 99),
    (24, 26, 56, 99, 99, 99, 99, 99),
    (47, 66, 99, 99, 99, 99, 99, 99),
    (99, 99, 99, 99, 99, 99, 99, 99),
    (99, 99, 99, 99, 99, 99, 99, 99),
    (99, 99, 99, 99, 99, 99, 99, 99),
    (99, 99, 99, 99, 99, 99, 99, 99),
)
# JFIF's RGB to YCbCr, full range; the chroma channels are centred on 128.
_YCBCR_FROM_RGB = ((0.299, 0.587, 0.114), (-0.168736, -0.331264, 0.5), (0.5, -0.418688, -0.081312))
_RGB_FROM_YCBCR = ((1.0, 0.0, 1.402), (1.0, -0.344136, -0.714136), (1.0, 1.772, 0.0))
_MAX_QUALITY = 100.0


def augment_camera_batch(
    rgb: jt.Shaped[Tensor, "batch 3 height width"],
    max_softening: float,
    max_noise_std: float,
    min_jpeg_quality: float,
    num_tiles: int,
    num_rows: int,
) -> jt.Shaped[Tensor, "batch 3 height width"]:
    """
    Applies the encoder traces to a collated [0, 255] camera batch, each at a strength drawn per camera frame.

    In camera order: a softer image as of a source resampled from a lower resolution, grain as an encoder that kept
    the sensor noise leaves it, and the quantization of a JPEG. A limit at its neutral value turns its effect off.

    Args:
        rgb: batched channel-first stitched camera images, on any device.
        max_softening: the largest share of a frame that is replaced by its resample from half the resolution; 0 for
            none.
        max_noise_std: the strongest grain in gray levels; 0 for none.
        min_jpeg_quality: the lowest JPEG quality of a frame, of 100; 100 for no quantization.
        num_tiles: cameras side by side in a row.
        num_rows: frames stacked top to bottom, the past rows above the anchor row.

    Returns:
        the augmented batch, same dtype, device and layout.
    """
    assert 0.0 <= max_softening <= 1.0, f"max_softening {max_softening} is not in [0, 1]"
    assert max_noise_std >= 0.0, f"max_noise_std {max_noise_std} is negative"
    assert 1.0 <= min_jpeg_quality <= _MAX_QUALITY, f"min_jpeg_quality {min_jpeg_quality} is not in [1, 100]"
    if max_softening == 0.0 and max_noise_std == 0.0 and min_jpeg_quality == _MAX_QUALITY:
        return rgb
    draws = torch.rand(rgb.shape[0], num_rows, num_tiles, 3, device=rgb.device)
    strengths = torch.stack(
        [
            draws[..., 0] * max_softening,
            draws[..., 1] * max_noise_std,
            min_jpeg_quality + draws[..., 2] * (_MAX_QUALITY - min_jpeg_quality),
        ],
        dim=-1,
    )
    # A random block grid: an encoder's blocks at the source resolution fall anywhere on the resized frame.
    offsets = torch.randint(0, _BLOCK, (2,))
    seed = int(torch.randint(0, 2**31 - 1, (1,)))
    return encoder_traces(rgb, strengths, int(offsets[0]), int(offsets[1]), seed, min_jpeg_quality < _MAX_QUALITY)


@kernelizable
def encoder_traces(
    rgb: jt.Shaped[Tensor, "batch 3 height width"],
    strengths: jt.Float[Tensor, "batch rows tiles 3"],
    offset_y: int,
    offset_x: int,
    seed: int,
    quantize: bool,
) -> jt.Shaped[Tensor, "batch 3 height width"]:
    """
    Softens, grains and JPEG-quantizes every camera frame of a stitched [0, 255] batch at its own strengths.

    Args:
        rgb: batched channel-first stitched camera images.
        strengths: per camera frame (image, row, tile): the share replaced by the resample from half the resolution,
            the grain's standard deviation in gray levels and the JPEG quality.
        offset_y: rows the JPEG block grid starts above the image's top row, below the block size.
        offset_x: columns the JPEG block grid starts left of the image's first column, below the block size.
        seed: seed of the grain; a kernel may draw another grain of the same distribution from it.
        quantize: apply the JPEG quantization; without it the qualities are unused.

    Returns:
        the augmented batch, same dtype, device and layout.
    """
    _, _, height, width = rgb.shape
    num_rows, num_tiles = strengths.shape[1:3]
    pixel_row = torch.arange(height, device=rgb.device) * num_rows // height
    pixel_tile = torch.arange(width, device=rgb.device) * num_tiles // width
    # Every frame's strengths spread over the frame's pixels.
    maps = strengths[:, pixel_row][:, :, pixel_tile].permute(0, 3, 1, 2)
    x = rgb.to(strengths.dtype)
    resampled = _resize(_resize(x, max(1, height // 2), max(1, width // 2), "area"), height, width, "bilinear")
    x = torch.lerp(x, resampled, maps[:, 0:1])
    generator = torch.Generator(device=rgb.device).manual_seed(seed)
    x = x + torch.randn(x.shape, generator=generator, device=x.device, dtype=x.dtype) * maps[:, 1:2]
    if quantize:
        x = jpeg_quantization(x, maps[:, 2:3], offset_y, offset_x)
    return x.round().clamp(0.0, 255.0).to(rgb.dtype)


def jpeg_quantization(
    rgb: jt.Float[Tensor, "batch 3 height width"],
    quality: jt.Float[Tensor, "batch 1 height width"],
    offset_y: int,
    offset_x: int,
) -> jt.Float[Tensor, "batch 3 height width"]:
    """
    The pixels a JPEG decoder returns: YCbCr with half-resolution chroma, 8 x 8 block transforms quantized by quality.

    Only the quantization, which is what changes the pixels; the entropy coding is skipped.

    Args:
        rgb: images in [0, 255].
        quality: the JPEG quality per pixel, in [1, 100]; a block takes the mean over its pixels.
        offset_y: rows the block grid starts above the image's top row, below the block size.
        offset_x: columns the block grid starts left of the image's first column, below the block size.

    Returns:
        the images after the quantization, not rounded or clamped.
    """
    height, width = rgb.shape[-2:]
    # Chroma blocks span twice the luma block, so the padded size is a multiple of that.
    span = 2 * _BLOCK
    padding = (
        offset_x,
        -(offset_x + width) % span,
        offset_y,
        -(offset_y + height) % span,
    )
    forward = rgb.new_tensor(_YCBCR_FROM_RGB)
    ycbcr = torch.einsum("oc,bchw->bohw", forward, F.pad(rgb, padding, mode="replicate"))
    quality = F.pad(quality, padding, mode="replicate")
    luma = _quantize_blocks(ycbcr[:, :1] - 128.0, F.avg_pool2d(quality, _BLOCK), rgb.new_tensor(_LUMA_STEPS))
    chroma = _quantize_blocks(
        F.avg_pool2d(ycbcr[:, 1:], 2),
        F.avg_pool2d(quality, span),
        rgb.new_tensor(_CHROMA_STEPS),
    )
    chroma = _resize(chroma, 2 * chroma.shape[-2], 2 * chroma.shape[-1], "bilinear")
    decoded = torch.einsum("oc,bchw->bohw", rgb.new_tensor(_RGB_FROM_YCBCR), torch.cat([luma, chroma], dim=1))
    return decoded[:, :, offset_y : offset_y + height, offset_x : offset_x + width] + 128.0


def quality_scale(quality: jt.Float[Tensor, "*shape"]) -> jt.Float[Tensor, "*shape"]:
    """
    libjpeg's scaling of the quantization tables with the JPEG quality, in percent of the quality-50 table.

    Args:
        quality: JPEG qualities in [1, 100].

    Returns:
        the scale of each quality.
    """
    return torch.where(quality < 50.0, quality.reciprocal() * 5000.0, quality * -2.0 + 200.0)


def _quantize_blocks(
    plane: jt.Float[Tensor, "batch channels height width"],
    quality: jt.Float[Tensor, "batch 1 block_rows block_columns"],
    steps: jt.Float[Tensor, "8 8"],
) -> jt.Float[Tensor, "batch channels height width"]:
    """
    Rounds the 8 x 8 block cosine transform of zero-centred planes to the quantization steps of each block's quality.

    Args:
        plane: the planes, their height and width multiples of the block size.
        quality: the JPEG quality of every block.
        steps: the quantization table at quality 50.

    Returns:
        the planes rebuilt from the rounded coefficients.
    """
    batch_size, channels, height, width = plane.shape
    block_rows, block_columns = height // _BLOCK, width // _BLOCK
    index = torch.arange(_BLOCK, device=plane.device, dtype=plane.dtype)
    cosine = torch.cos(math.pi * (2 * index[None, :] + 1) * index[:, None] / (2 * _BLOCK)) * math.sqrt(2 / _BLOCK)
    cosine[0] = math.sqrt(1 / _BLOCK)
    scale = quality_scale(quality)
    block_steps = ((steps * scale.view(batch_size, 1, block_rows, block_columns, 1, 1) + 50.0) / 100.0).floor()
    block_steps = block_steps.clamp(1.0, 255.0)
    blocks = plane.reshape(batch_size, channels, block_rows, _BLOCK, block_columns, _BLOCK).permute(0, 1, 2, 4, 3, 5)
    coefficients = cosine @ blocks @ cosine.T
    coefficients = torch.round(coefficients / block_steps) * block_steps
    blocks = cosine.T @ coefficients @ cosine
    return blocks.permute(0, 1, 2, 4, 3, 5).reshape(batch_size, channels, height, width)


def _resize(
    x: jt.Float[Tensor, "batch channels height width"],
    height: int,
    width: int,
    mode: str,
) -> jt.Float[Tensor, "batch channels out_height out_width"]:
    """
    Resizes images, without corner alignment where the mode interpolates.

    Args:
        x: the images.
        height: the output height.
        width: the output width.
        mode: "area" or "bilinear".

    Returns:
        the resized images.
    """
    align_corners = False if mode == "bilinear" else None
    return cast("Tensor", F.interpolate(x, size=(height, width), mode=mode, align_corners=align_corners))  # pyright: ignore[reportUnknownMemberType]
