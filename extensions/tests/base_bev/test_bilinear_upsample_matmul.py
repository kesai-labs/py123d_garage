# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""The matrix-product up-sample kernel computes F.interpolate's bilinear values and gradients, on both memory layouts."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from py123d_garage_extensions.base_bev.upsample import bilinear_upsample_matmul


@pytest.mark.parametrize("channels_last", [False, True], ids=["nchw", "channels_last"])
@pytest.mark.parametrize(
    ("in_size", "out_size"),
    [((8, 32), (64, 256)), ((8, 8), (64, 64)), ((8, 32), (11, 44)), ((8, 11), (16, 22)), ((5, 7), (3, 4))],
)
def test_bilinear_matmul_matches_interpolate(
    in_size: tuple[int, int],
    out_size: tuple[int, int],
    channels_last: bool,
) -> None:
    """
    The matrix-product up-sample computes bilinear's values and gradients, including uneven ratios and edges, and
    keeps a channels-last input's layout.
    """
    features = torch.randn(2, 3, *in_size, dtype=torch.float64)
    if channels_last:
        features = features.to(memory_format=torch.channels_last)
    features.requires_grad_()
    reference = F.interpolate(features, size=tuple(out_size), mode="bilinear", align_corners=False)
    matmul = bilinear_upsample_matmul(features, out_size)
    assert matmul.is_contiguous(memory_format=torch.channels_last) == channels_last
    torch.testing.assert_close(matmul, reference, atol=1e-6, rtol=1e-6)
    upstream = torch.randn_like(reference)
    (reference_grad,) = torch.autograd.grad(reference, features, upstream)
    (matmul_grad,) = torch.autograd.grad(matmul, features, upstream)
    torch.testing.assert_close(matmul_grad, reference_grad, atol=1e-6, rtol=1e-6)


def test_bilinear_matmul_keeps_an_fp32_map_under_bf16_autocast() -> None:
    """Under bf16 autocast an fp32 map stays fp32, values and gradient, as with F.interpolate."""
    features = torch.randn(2, 3, 16, 11, requires_grad=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        reference = F.interpolate(features, size=(128, 88), mode="bilinear", align_corners=False)
        matmul = bilinear_upsample_matmul(features, (128, 88))
    assert matmul.dtype == reference.dtype == torch.float32
    torch.testing.assert_close(matmul, reference, atol=1e-5, rtol=1e-5)
    upstream = torch.randn_like(reference)
    (reference_grad,) = torch.autograd.grad(reference, features, upstream)
    (matmul_grad,) = torch.autograd.grad(matmul, features, upstream)
    torch.testing.assert_close(matmul_grad, reference_grad, atol=1e-4, rtol=1e-5)
