# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""The fused fusion residual, x + bilinear_upsample(grid), matches torch's bilinear interpolation in fp64."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
pytest.importorskip("py123d_garage_extensions")

from py123d_garage_extensions.cuda_ops import unsupported_reason

if (_unsupported := unsupported_reason("fusion_upsample_add")) is not None:
    pytest.skip(_unsupported, allow_module_level=True)

from py123d_garage_extensions.base_bev.upsample import bilinear_upsample_matmul
from py123d_garage_extensions.transfuser.fusion import (
    _supports_upsample_add,  # pyright: ignore[reportPrivateUsage]
    fusion_upsample_add,
    upsample_add,
)

# The 200 recipe's image (16 x 11 anchors) and BEV (8 x 8) stages, and odd factors and sizes.
SHAPES = [
    (2, 64, 16, 11, 128, 88),
    (2, 128, 16, 11, 64, 44),
    (2, 256, 16, 11, 32, 22),
    (2, 64, 8, 8, 64, 64),
    (3, 16, 5, 7, 15, 21),
    (1, 8, 3, 4, 10, 9),
]


@pytest.mark.parametrize(("batch", "channels", "grid_height", "grid_width", "height", "width"), SHAPES)
def test_matches_bilinear_interpolation(
    batch: int,
    channels: int,
    grid_height: int,
    grid_width: int,
    height: int,
    width: int,
) -> None:
    torch.manual_seed(0)
    x = torch.randn(batch, channels, height, width, device="cuda").to(torch.bfloat16)
    x = x.contiguous(memory_format=torch.channels_last).requires_grad_(True)
    grid = torch.randn(batch, channels, grid_height, grid_width, device="cuda").to(torch.bfloat16)
    grid = grid.contiguous(memory_format=torch.channels_last).requires_grad_(True)
    out = fusion_upsample_add(x, grid)
    assert out.is_contiguous(memory_format=torch.channels_last)

    x64 = x.detach().double().requires_grad_(True)
    grid64 = grid.detach().double().requires_grad_(True)
    reference = x64 + F.interpolate(grid64, size=(height, width), mode="bilinear", align_corners=False)
    # The matmul form the recipe trains with is the same interpolation.
    torch.testing.assert_close(
        x64 + bilinear_upsample_matmul(grid64, (height, width)),
        reference,
        rtol=1e-12,
        atol=1e-12,
    )
    # One bf16 rounding of the fp32 sum.
    torch.testing.assert_close(out.double(), reference, rtol=2**-8, atol=1e-5)

    grad = torch.randn(batch, channels, height, width, device="cuda").to(torch.bfloat16)
    grad = grad.contiguous(memory_format=torch.channels_last)
    out.backward(grad)
    reference.backward(grad.double())
    assert x.grad is not None
    assert grid.grad is not None
    assert grid64.grad is not None
    torch.testing.assert_close(x.grad.double(), grad.double(), rtol=0, atol=0)
    scale = grid64.grad.abs().max().item()
    torch.testing.assert_close(grid.grad.double(), grid64.grad, rtol=2**-8, atol=1e-3 * scale)


def test_the_kernel_takes_over_garage_upsample_add_under_bf16_autocast() -> None:
    """
    The registered kernel supports a bf16 channels-last call and declines, with a reason, a mismatched batch and an
    fp32 grid, whose values and gradient it would round to bf16.
    """
    torch.manual_seed(0)
    x = torch.randn(2, 64, 32, 22, device="cuda", dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    grid = torch.randn(2, 64, 8, 11, device="cuda", dtype=torch.bfloat16)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        assert _supports_upsample_add(x, grid) is True
        out = upsample_add(x, grid)
        reason = _supports_upsample_add(x, grid[:1])
        fp32_reason = _supports_upsample_add(x, grid.float())
    assert isinstance(reason, str)
    assert "batch" in reason
    assert isinstance(fp32_reason, str)
    assert "bf16 grid" in fp32_reason
    reference = x.float() + bilinear_upsample_matmul(grid.float(), (x.shape[2], x.shape[3]))
    torch.testing.assert_close(out.float(), reference, rtol=2e-2, atol=2e-2)
