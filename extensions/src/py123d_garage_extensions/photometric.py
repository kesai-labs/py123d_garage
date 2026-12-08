# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""
Triton kernels of the photometric augmentation's encoder traces: four passes over the camera batch instead of forty.

    half      the 2 x 2 means of the image, the area resample to half the resolution
    prepare   softening, grain, RGB to YCbCr, replicate padding to the block grid and the 2 x 2 chroma means
    quantize  8 x 8 block cosine transform, quantization by the block's JPEG quality and the inverse, in place
    finish    bilinear chroma upsampling, YCbCr to RGB and rounding to uint8

The arithmetic and the planes between the passes are float32, the matrix products in IEEE precision: the tensor
cores' default float32 mode rounds enough to flip the quantization of 6 % of the pixels. The grain comes from Triton's
counter-based generator, so it has the native function's distribution but not its numbers.
"""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportUnknownParameterType=false, reportMissingParameterType=false, reportUntypedFunctionDecorator=false, reportMissingImports=false, reportIndexIssue=false, reportOperatorIssue=false, reportArgumentType=false, reportCallIssue=false, reportAttributeAccessIssue=false, reportUnusedVariable=false

from __future__ import annotations

import functools
import math
from typing import Any

import torch
from torch import Tensor
from torch.nn import functional as F

from py123d_garage.common.sensor import photometric_augmentation
from py123d_garage.common.sensor.photometric_augmentation import encoder_traces
from py123d_garage_extensions.registry import Support, kernel

_BLOCK = 8
# Elements per program of the per-pixel passes, chroma cells per program of prepare, blocks per program of quantize.
_PIXELS = 1024
_CELLS = 256
_BLOCKS = 32
# The check passes a kernel whose pixels differ from native torch's at most this often and by at most this much:
# both round float32 arithmetic, so a coefficient next to a rounding boundary may land on either side, which moves
# the pixels of its block by up to an eighth of its quantization step.
_MAX_DIFFERING_SHARE = 1e-3
_MAX_DIFFERENCE = 16


@functools.cache
def _kernels() -> tuple[Any, Any, Any, Any]:
    """
    Build the four kernels on first use, so the package imports without triton.

    Returns:
        the half, prepare, quantize and finish kernels.
    """
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    @triton.jit
    def _half(rgb_ptr, half_ptr, total, H, W, H2, W2, N: tl.constexpr):
        index = tl.program_id(0) * N + tl.arange(0, N)
        mask = index < total
        plane = index // (H2 * W2)
        rest = index % (H2 * W2)
        i = rest // W2
        j = rest % W2
        base = (plane * H + 2 * i) * W + 2 * j
        total_value = (
            tl.load(rgb_ptr + base, mask=mask, other=0).to(tl.float32)
            + tl.load(rgb_ptr + base + 1, mask=mask, other=0).to(tl.float32)
            + tl.load(rgb_ptr + base + W, mask=mask, other=0).to(tl.float32)
            + tl.load(rgb_ptr + base + W + 1, mask=mask, other=0).to(tl.float32)
        )
        tl.store(half_ptr + index, total_value * 0.25, mask=mask)

    @triton.jit(do_not_specialize=["offset_y", "offset_x", "seed", "ROWS", "TILES"])
    def _prepare(
        rgb_ptr,
        half_ptr,
        params_ptr,
        luma_ptr,
        chroma_ptr,
        total,
        H,
        W,
        H2,
        W2,
        HP,
        WP,
        H2P,
        W2P,
        ROWS,
        TILES,
        offset_y,
        offset_x,
        seed,
        N: tl.constexpr,
    ):
        cell = tl.program_id(0) * N + tl.arange(0, N)
        mask = cell < total
        b = cell // (H2P * W2P)
        rest = cell % (H2P * W2P)
        cy = rest // W2P
        cx = rest % W2P
        cb_sum = tl.zeros([N], dtype=tl.float32)
        cr_sum = tl.zeros([N], dtype=tl.float32)
        for dy in tl.static_range(2):
            for dx in tl.static_range(2):
                py = 2 * cy + dy
                px = 2 * cx + dx
                y = tl.minimum(tl.maximum(py - offset_y, 0), H - 1)
                x = tl.minimum(tl.maximum(px - offset_x, 0), W - 1)
                # torch's bilinear upsampling by two without corner alignment: the source position is y / 2 - 0.25.
                ky = y // 2
                odd_y = (y % 2) == 1
                i0 = tl.where(odd_y, ky, tl.maximum(ky - 1, 0))
                ly = tl.where(odd_y, 0.25, tl.where(ky > 0, 0.75, 0.0))
                i1 = tl.minimum(i0 + 1, H2 - 1)
                kx = x // 2
                odd_x = (x % 2) == 1
                j0 = tl.where(odd_x, kx, tl.maximum(kx - 1, 0))
                lx = tl.where(odd_x, 0.25, tl.where(kx > 0, 0.75, 0.0))
                j1 = tl.minimum(j0 + 1, W2 - 1)
                frame = ((b * ROWS + y * ROWS // H) * TILES + x * TILES // W) * 3
                softening = tl.load(params_ptr + frame, mask=mask, other=0.0)
                noise_std = tl.load(params_ptr + frame + 1, mask=mask, other=0.0)
                r = tl.zeros([N], dtype=tl.float32)
                g = tl.zeros([N], dtype=tl.float32)
                bl = tl.zeros([N], dtype=tl.float32)
                for c in tl.static_range(3):
                    plane = b * 3 + c
                    pixel = (plane * H + y) * W + x
                    value = tl.load(rgb_ptr + pixel, mask=mask, other=0).to(tl.float32)
                    half_base = plane * H2
                    top = (1.0 - lx) * tl.load(half_ptr + (half_base + i0) * W2 + j0, mask=mask, other=0.0).to(
                        tl.float32,
                    ) + lx * tl.load(half_ptr + (half_base + i0) * W2 + j1, mask=mask, other=0.0)
                    bottom = (1.0 - lx) * tl.load(half_ptr + (half_base + i1) * W2 + j0, mask=mask, other=0.0).to(
                        tl.float32,
                    ) + lx * tl.load(half_ptr + (half_base + i1) * W2 + j1, mask=mask, other=0.0)
                    resampled = (1.0 - ly) * top + ly * bottom
                    value = value + softening * (resampled - value)
                    value = value + tl.randn(seed, pixel) * noise_std
                    if c == 0:
                        r = value
                    elif c == 1:
                        g = value
                    else:
                        bl = value
                luma = 0.299 * r + 0.587 * g + 0.114 * bl - 128.0
                cb_sum += -0.168736 * r - 0.331264 * g + 0.5 * bl
                cr_sum += 0.5 * r - 0.418688 * g - 0.081312 * bl
                tl.store(luma_ptr + (b * HP + py) * WP + px, luma, mask=mask)
        chroma = (b * 2 * H2P + cy) * W2P + cx
        tl.store(chroma_ptr + chroma, cb_sum * 0.25, mask=mask)
        tl.store(chroma_ptr + chroma + H2P * W2P, cr_sum * 0.25, mask=mask)

    @triton.jit(do_not_specialize=["PLANES"])
    def _quantize(
        plane_ptr,
        scale_ptr,
        steps_ptr,
        basis_ptr,
        basis_t_ptr,
        total,
        PLANES,
        BLOCK_ROWS,
        BLOCK_COLUMNS,
        WIDTH,
        N: tl.constexpr,
    ):
        # Blocks are numbered over (image, plane, block row, block column); the scale is per (image, block).
        block = tl.program_id(0) * N + tl.arange(0, N)
        mask = block < total
        per_plane = BLOCK_ROWS * BLOCK_COLUMNS
        plane = block // per_plane
        rest = block % per_plane
        block_row = rest // BLOCK_COLUMNS
        block_column = rest % BLOCK_COLUMNS
        within = tl.arange(0, 64)
        base = (plane * BLOCK_ROWS * 8 + block_row * 8) * WIDTH + block_column * 8
        offsets = base[:, None] + (within // 8)[None, :] * WIDTH + (within % 8)[None, :]
        values = tl.load(plane_ptr + offsets, mask=mask[:, None], other=0.0)
        square = within[:, None] * 64 + within[None, :]
        basis = tl.load(basis_ptr + square)
        basis_t = tl.load(basis_t_ptr + square)
        coefficients = tl.dot(values, basis, input_precision="ieee")
        scale = tl.load(scale_ptr + (plane // PLANES) * per_plane + rest, mask=mask, other=100.0)
        # Native torch's operations: no fused multiply-add, and its division by a scalar multiplies by the reciprocal.
        steps = libdevice.mul_rn(tl.load(steps_ptr + within)[None, :], scale[:, None])
        steps = tl.floor((steps + 50.0) * 0.01)
        steps = tl.minimum(tl.maximum(steps, 1.0), 255.0)
        coefficients = libdevice.rint(coefficients / steps) * steps
        values = tl.dot(coefficients, basis_t, input_precision="ieee")
        tl.store(plane_ptr + offsets, values, mask=mask[:, None])

    @triton.jit(do_not_specialize=["offset_y", "offset_x"])
    def _finish(
        luma_ptr,
        chroma_ptr,
        out_ptr,
        total,
        H,
        W,
        HP,
        WP,
        H2P,
        W2P,
        offset_y,
        offset_x,
        N: tl.constexpr,
    ):
        index = tl.program_id(0) * N + tl.arange(0, N)
        mask = index < total
        b = index // (H * W)
        rest = index % (H * W)
        y = rest // W
        x = rest % W
        py = y + offset_y
        px = x + offset_x
        ky = py // 2
        odd_y = (py % 2) == 1
        i0 = tl.where(odd_y, ky, tl.maximum(ky - 1, 0))
        ly = tl.where(odd_y, 0.25, tl.where(ky > 0, 0.75, 0.0))
        i1 = tl.minimum(i0 + 1, H2P - 1)
        kx = px // 2
        odd_x = (px % 2) == 1
        j0 = tl.where(odd_x, kx, tl.maximum(kx - 1, 0))
        lx = tl.where(odd_x, 0.25, tl.where(kx > 0, 0.75, 0.0))
        j1 = tl.minimum(j0 + 1, W2P - 1)
        luma = tl.load(luma_ptr + (b * HP + py) * WP + px, mask=mask, other=0.0)
        cb_base = b * 2 * H2P
        cr_base = cb_base + H2P
        cb = (1.0 - ly) * (
            (1.0 - lx) * tl.load(chroma_ptr + (cb_base + i0) * W2P + j0, mask=mask, other=0.0)
            + lx * tl.load(chroma_ptr + (cb_base + i0) * W2P + j1, mask=mask, other=0.0)
        ) + ly * (
            (1.0 - lx) * tl.load(chroma_ptr + (cb_base + i1) * W2P + j0, mask=mask, other=0.0)
            + lx * tl.load(chroma_ptr + (cb_base + i1) * W2P + j1, mask=mask, other=0.0)
        )
        cr = (1.0 - ly) * (
            (1.0 - lx) * tl.load(chroma_ptr + (cr_base + i0) * W2P + j0, mask=mask, other=0.0)
            + lx * tl.load(chroma_ptr + (cr_base + i0) * W2P + j1, mask=mask, other=0.0)
        ) + ly * (
            (1.0 - lx) * tl.load(chroma_ptr + (cr_base + i1) * W2P + j0, mask=mask, other=0.0)
            + lx * tl.load(chroma_ptr + (cr_base + i1) * W2P + j1, mask=mask, other=0.0)
        )
        red = luma + 1.402 * cr + 128.0
        green = luma - 0.344136 * cb - 0.714136 * cr + 128.0
        blue = luma + 1.772 * cb + 128.0
        pixel = (b * 3 * H + y) * W + x
        tl.store(out_ptr + pixel, tl.minimum(tl.maximum(libdevice.rint(red), 0.0), 255.0).to(tl.uint8), mask=mask)
        tl.store(
            out_ptr + pixel + H * W,
            tl.minimum(tl.maximum(libdevice.rint(green), 0.0), 255.0).to(tl.uint8),
            mask=mask,
        )
        tl.store(
            out_ptr + pixel + 2 * H * W,
            tl.minimum(tl.maximum(libdevice.rint(blue), 0.0), 255.0).to(tl.uint8),
            mask=mask,
        )

    return _half, _prepare, _quantize, _finish


@functools.cache
def _constants(device: torch.device) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """
    The transform basis, its transpose and the two quantization tables on a device.

    Args:
        device: the device.

    Returns:
        basis[pixel i * 8 + j, coefficient u * 8 + v], its transpose, the luma steps and the chroma steps.
    """
    index = torch.arange(_BLOCK, dtype=torch.float64)
    cosine = torch.cos(math.pi * (2 * index[None, :] + 1) * index[:, None] / (2 * _BLOCK)) * math.sqrt(2 / _BLOCK)
    cosine[0] = math.sqrt(1 / _BLOCK)
    basis = torch.einsum("ui,vj->ijuv", cosine, cosine).reshape(64, 64).float().to(device).contiguous()
    return (
        basis,
        basis.T.contiguous(),
        torch.tensor(photometric_augmentation._LUMA_STEPS, dtype=torch.float32, device=device).reshape(-1),
        torch.tensor(photometric_augmentation._CHROMA_STEPS, dtype=torch.float32, device=device).reshape(-1),
    )


def _block_scales(
    strengths: Tensor,
    height: int,
    width: int,
    padding: tuple[int, int, int, int],
) -> tuple[Tensor, Tensor]:
    """
    The table scales of the luma and chroma blocks, from the frames' qualities by the native function's operations:
    a quality next to a step's rounding boundary must round the same way, or a whole frame quantizes differently.

    Args:
        strengths: per camera frame: softening share, grain standard deviation, JPEG quality.
        height: the images' height.
        width: the images' width.
        padding: the replicate padding to the block grid, left, right, top and bottom.

    Returns:
        the scales of the luma blocks and of the chroma blocks, per image.
    """
    rows, tiles = strengths.shape[1:3]
    pixel_row = torch.arange(height, device=strengths.device) * rows // height
    pixel_tile = torch.arange(width, device=strengths.device) * tiles // width
    quality = F.pad(strengths[..., 2][:, pixel_row][:, :, pixel_tile].unsqueeze(1), padding, mode="replicate")
    return (
        photometric_augmentation.quality_scale(F.avg_pool2d(quality, _BLOCK))[:, 0].contiguous(),
        photometric_augmentation.quality_scale(F.avg_pool2d(quality, 2 * _BLOCK))[:, 0].contiguous(),
    )


def _supports(rgb: Tensor, strengths: Tensor, offset_y: int, offset_x: int, seed: int, quantize: bool) -> Support:
    del strengths, offset_y, offset_x, seed
    if not rgb.is_cuda:
        return "needs CUDA"
    if rgb.dtype != torch.uint8:
        return f"needs uint8 images; got {rgb.dtype}"
    if rgb.shape[-2] % 2 or rgb.shape[-1] % 2:
        return "needs an even height and width"
    if not quantize:
        return "runs with the JPEG quantization only"
    return True


def _example() -> tuple[tuple[Any, ...], dict[str, Any]] | None:
    """
    One call without grain, which is the only part a kernel may draw differently: two rows of three cameras, each
    frame with its own softening and quality, on an off-grid block offset. The training step never calls the function.

    Returns:
        the call's arguments, or None without CUDA.
    """
    if not torch.cuda.is_available():
        return None
    generator = torch.Generator(device="cuda").manual_seed(0)
    coarse = torch.rand(8, 3, 32, 66, device="cuda", generator=generator) * 200 + 20
    rgb = torch.nn.functional.interpolate(coarse, size=(256, 528), mode="bilinear", align_corners=False)
    rgb = (rgb + torch.randn(rgb.shape, device="cuda", generator=generator) * 4).clamp(0, 255).to(torch.uint8)
    draws = torch.rand(8, 2, 3, 3, device="cuda", generator=generator)
    strengths = torch.stack([draws[..., 0] * 0.3, torch.zeros_like(draws[..., 1]), 60 + draws[..., 2] * 40], dim=-1)
    return (rgb, strengths, 3, 5, 0, True), {}


def _same_pixels(result: Tensor, native: Tensor, rgb: Tensor, strengths: Tensor, *_: Any) -> str | None:
    """
    Compare a kernel's images with native torch's on a call without grain.

    Args:
        result: the kernel's images.
        native: native torch's images.
        rgb: the call's images.
        strengths: the call's strengths.
        *_: the call's other arguments.

    Returns:
        None where they agree up to rounding, else what differs.
    """
    del rgb
    if bool((strengths[..., 1] != 0).any()):
        return None
    difference = (result.to(torch.int16) - native.to(torch.int16)).abs()
    share, largest = float((difference > 0).float().mean()), int(difference.max())
    if share > _MAX_DIFFERING_SHARE or largest > _MAX_DIFFERENCE:
        return f"{share:.2e} of the pixels differ from native torch, by up to {largest} gray levels"
    return None


@kernel(encoder_traces, supports=_supports, example=_example, same_result=_same_pixels)
def encoder_traces_triton(
    rgb: Tensor,
    strengths: Tensor,
    offset_y: int,
    offset_x: int,
    seed: int,
    quantize: bool,
) -> Tensor:
    """
    encoder_traces as four Triton passes.

    Args:
        rgb: uint8 stitched camera images on a GPU, of even height and width.
        strengths: per camera frame: softening share, grain standard deviation, JPEG quality.
        offset_y: rows the block grid starts above the image.
        offset_x: columns the block grid starts left of the image.
        seed: seed of the grain.
        quantize: must be true.

    Returns:
        the augmented uint8 images.
    """
    del quantize
    import triton

    half_kernel, prepare_kernel, quantize_kernel, finish_kernel = _kernels()
    batch, _, height, width = rgb.shape
    rgb = rgb.contiguous()
    rows, tiles = strengths.shape[1:3]
    strengths = strengths.float().contiguous()
    span = 2 * _BLOCK
    padded_height = offset_y + height + (-(offset_y + height)) % span
    padded_width = offset_x + width + (-(offset_x + width)) % span
    basis, basis_t, luma_steps, chroma_steps = _constants(rgb.device)
    half = torch.empty(batch, 3, height // 2, width // 2, dtype=torch.float32, device=rgb.device)
    luma = torch.empty(batch, 1, padded_height, padded_width, dtype=torch.float32, device=rgb.device)
    chroma = torch.empty(batch, 2, padded_height // 2, padded_width // 2, dtype=torch.float32, device=rgb.device)
    out = torch.empty_like(rgb)
    scale_luma, scale_chroma = _block_scales(
        strengths,
        height,
        width,
        (offset_x, padded_width - offset_x - width, offset_y, padded_height - offset_y - height),
    )

    total = half.numel()
    half_kernel[(triton.cdiv(total, _PIXELS),)](rgb, half, total, height, width, height // 2, width // 2, N=_PIXELS)
    total = batch * (padded_height // 2) * (padded_width // 2)
    prepare_kernel[(triton.cdiv(total, _CELLS),)](
        rgb,
        half,
        strengths,
        luma,
        chroma,
        total,
        height,
        width,
        height // 2,
        width // 2,
        padded_height,
        padded_width,
        padded_height // 2,
        padded_width // 2,
        rows,
        tiles,
        offset_y,
        offset_x,
        seed,
        N=_CELLS,
    )
    total = batch * (padded_height // _BLOCK) * (padded_width // _BLOCK)
    quantize_kernel[(triton.cdiv(total, _BLOCKS),)](
        luma,
        scale_luma,
        luma_steps,
        basis,
        basis_t,
        total,
        1,
        padded_height // _BLOCK,
        padded_width // _BLOCK,
        padded_width,
        N=_BLOCKS,
    )
    total = batch * 2 * (padded_height // span) * (padded_width // span)
    quantize_kernel[(triton.cdiv(total, _BLOCKS),)](
        chroma,
        scale_chroma,
        chroma_steps,
        basis,
        basis_t,
        total,
        2,
        padded_height // span,
        padded_width // span,
        padded_width // 2,
        N=_BLOCKS,
    )
    total = batch * height * width
    finish_kernel[(triton.cdiv(total, _PIXELS),)](
        luma,
        chroma,
        out,
        total,
        height,
        width,
        padded_height,
        padded_width,
        padded_height // 2,
        padded_width // 2,
        offset_y,
        offset_x,
        N=_PIXELS,
    )
    return out
