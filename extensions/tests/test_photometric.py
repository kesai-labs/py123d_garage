# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""
The Triton encoder traces against native torch: the same pixels without grain up to rounding, a grain of the same
strength per camera frame, and the calls the kernel declines.
"""

from __future__ import annotations

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
pytest.importorskip("py123d_garage_extensions")

from py123d_garage_extensions.photometric import _example, _same_pixels, _supports, encoder_traces_triton

from py123d_garage.common.sensor.photometric_augmentation import encoder_traces


def _images(batch: int, height: int, width: int) -> torch.Tensor:
    generator = torch.Generator(device="cuda").manual_seed(1)
    coarse = torch.rand(batch, 3, height // 8, width // 8, device="cuda", generator=generator) * 200 + 20
    smooth = torch.nn.functional.interpolate(coarse, size=(height, width), mode="bilinear", align_corners=False)
    return (smooth + torch.randn(smooth.shape, device="cuda", generator=generator) * 4).clamp(0, 255).to(torch.uint8)


def _strengths(batch: int, rows: int, tiles: int, noise_std: float) -> torch.Tensor:
    generator = torch.Generator(device="cuda").manual_seed(2)
    draws = torch.rand(batch, rows, tiles, 3, device="cuda", generator=generator)
    return torch.stack([draws[..., 0] * 0.3, draws[..., 1] * noise_std, 50 + draws[..., 2] * 50], dim=-1)


def test_the_example_passes_its_own_check() -> None:
    built = _example()
    assert built is not None
    args, kwargs = built
    assert _supports(*args, **kwargs) is True
    native = encoder_traces.native(*args, **kwargs)
    assert _same_pixels(encoder_traces_triton(*args, **kwargs), native, *args, **kwargs) is None
    assert not torch.equal(native, args[0])


@pytest.mark.parametrize(
    ("height", "width", "rows", "tiles", "offset_y", "offset_x"),
    [
        (512, 352, 2, 1, 0, 0),
        (512, 352, 2, 1, 7, 7),
        (256, 1056, 1, 3, 3, 5),
        (64, 100, 2, 3, 1, 6),
        (38, 50, 1, 1, 4, 2),
    ],
)
def test_same_pixels_as_native_without_grain(
    height: int,
    width: int,
    rows: int,
    tiles: int,
    offset_y: int,
    offset_x: int,
) -> None:
    rgb = _images(6, height, width)
    strengths = _strengths(6, rows, tiles, noise_std=0.0)
    native = encoder_traces.native(rgb, strengths, offset_y, offset_x, 0, True)
    result = encoder_traces_triton(rgb, strengths, offset_y, offset_x, 0, True)
    assert result.dtype == torch.uint8
    assert result.shape == rgb.shape
    assert _same_pixels(result, native, rgb, strengths) is None


def test_the_grain_has_the_native_strength_per_frame() -> None:
    rgb = _images(16, 256, 352)
    grained = _strengths(16, 2, 1, noise_std=3.0)
    grained[..., 0], grained[..., 2] = 0.0, 100.0
    clean = grained.clone()
    clean[..., 1] = 0.0

    def frame_std(function) -> torch.Tensor:
        difference = function(rgb, grained, 0, 0, 5, True).float() - function(rgb, clean, 0, 0, 5, True).float()
        return difference.view(16, 3, 2, 128, 352).std(dim=(1, 3, 4))

    kernel_std, native_std = frame_std(encoder_traces_triton), frame_std(encoder_traces.native)
    assert float((kernel_std / native_std - 1.0).abs().max()) < 0.03
    first = encoder_traces_triton(rgb, grained, 0, 0, 5, True)
    assert torch.equal(first, encoder_traces_triton(rgb, grained, 0, 0, 5, True))
    assert not torch.equal(first, encoder_traces_triton(rgb, grained, 0, 0, 6, True))


def test_declined_calls() -> None:
    rgb = _images(2, 64, 96)
    strengths = _strengths(2, 1, 1, noise_std=0.0)
    assert _supports(rgb, strengths, 0, 0, 0, True) is True
    assert _supports(rgb.cpu(), strengths.cpu(), 0, 0, 0, True) is not True
    assert _supports(rgb.float(), strengths, 0, 0, 0, True) is not True
    assert _supports(rgb[:, :, :63], strengths, 0, 0, 0, True) is not True
    assert _supports(rgb, strengths, 0, 0, 0, False) is not True
