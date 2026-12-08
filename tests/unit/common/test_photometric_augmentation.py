# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""Unit tests for the photometric camera augmentation, run on CPU tensors."""

from __future__ import annotations

import pytest
import torch

from py123d_garage.common.sensor.photometric_augmentation import augment_camera_batch, jpeg_quantization
from py123d_garage.config.schema.training.photometric_augmentation_config import PhotometricAugmentationConfig

# The limits at which each effect does nothing.
_OFF = {"max_softening": 0.0, "max_noise_std": 0.0, "min_jpeg_quality": 100.0}
_EFFECTS = [{"max_softening": 0.3}, {"max_noise_std": 3.0}, {"min_jpeg_quality": 75.0}]


def _uint8_batch(height: int, width: int, seed: int = 0) -> torch.Tensor:
    """
    Draws a reproducible uint8 camera batch with smooth content, as a camera image has.

    Args:
        height: image height.
        width: image width.
        seed: generator seed for the pixel draw.

    Returns:
        a (4, 3, height, width) uint8 batch.
    """
    generator = torch.Generator().manual_seed(seed)
    coarse = torch.rand(4, 3, max(2, height // 8), max(2, width // 8), generator=generator) * 160 + 48
    smooth = torch.nn.functional.interpolate(coarse, size=(height, width), mode="bilinear", align_corners=False)
    return smooth.round().to(torch.uint8)


def _augment(rgb: torch.Tensor, limits: dict[str, float], num_tiles: int, num_rows: int) -> torch.Tensor:
    """
    Runs the augmentation with every effect off except the given limits.

    Args:
        rgb: the camera batch.
        limits: the limits that differ from the neutral ones.
        num_tiles: cameras side by side in a row.
        num_rows: frames stacked top to bottom.

    Returns:
        the augmented batch.
    """
    return augment_camera_batch(rgb, **{**_OFF, **limits}, num_tiles=num_tiles, num_rows=num_rows)


def test_neutral_limits_are_exact_identity() -> None:
    rgb = _uint8_batch(32, 96)
    assert torch.equal(_augment(rgb, {}, num_tiles=3, num_rows=1), rgb)


@pytest.mark.parametrize(("num_tiles", "num_rows", "width"), [(3, 1, 96), (4, 2, 128), (3, 2, 100)])
def test_the_default_limits_keep_the_layout_and_change_pixels(num_tiles: int, num_rows: int, width: int) -> None:
    rgb = _uint8_batch(64, width)
    config = PhotometricAugmentationConfig()
    torch.manual_seed(0)
    out = augment_camera_batch(
        rgb,
        config.max_softening,
        config.max_noise_std,
        config.min_jpeg_quality,
        num_tiles=num_tiles,
        num_rows=num_rows,
    )
    assert out.shape == rgb.shape
    assert out.dtype == torch.uint8
    assert not torch.equal(out, rgb)


@pytest.mark.parametrize("limits", _EFFECTS)
def test_each_effect_alone_changes_pixels_a_little(limits: dict[str, float]) -> None:
    rgb = _uint8_batch(64, 96)
    torch.manual_seed(0)
    out = _augment(rgb, limits, num_tiles=3, num_rows=2)
    error = (out.float() - rgb.float()).pow(2).mean().sqrt()
    assert 0.0 < float(error) < 6.0


def test_every_camera_frame_draws_its_own_strength() -> None:
    row = torch.full((4, 3, 32, 96), 128, dtype=torch.uint8)
    rgb = torch.cat([row, row], dim=2)
    torch.manual_seed(0)
    out = _augment(rgb, {"max_noise_std": 3.0}, num_tiles=3, num_rows=2)
    # The grain of each of the 4 x 2 x 3 frames: constant inside a frame, different between frames.
    grain = (out.float() - 128.0).view(4, 3, 2, 32, 3, 32).std(dim=(1, 3, 5))
    assert float(grain.max()) < 3.3
    assert float(grain.max() - grain.min()) > 1.0
    past, anchor = grain[:, 0], grain[:, 1]
    assert float((past - anchor).abs().max()) > 0.5


def test_jpeg_quantization_loses_more_at_a_lower_quality() -> None:
    rgb = _uint8_batch(48, 80).float()

    def error(quality: float) -> float:
        """
        The root mean square error of the quantization at one quality.

        Args:
            quality: the JPEG quality of every pixel.

        Returns:
            the error in gray levels.
        """
        decoded = jpeg_quantization(rgb, torch.full((4, 1, 48, 80), quality), 0, 0)
        return float((decoded - rgb).pow(2).mean().sqrt())

    assert error(100.0) < error(75.0) < error(30.0)
    # Without colour the half-resolution chroma loses nothing, and quality 100 only rounds the coefficients.
    grey = rgb.mean(dim=1, keepdim=True).expand(-1, 3, -1, -1)
    decoded = jpeg_quantization(grey, torch.full((4, 1, 48, 80), 100.0), 0, 0)
    assert float((decoded - grey).abs().max()) < 1.0


@pytest.mark.parametrize(("height", "width", "offset_y", "offset_x"), [(37, 53, 3, 5), (16, 16, 0, 0), (64, 100, 7, 7)])
def test_jpeg_quantization_keeps_any_size_at_any_block_offset(
    height: int,
    width: int,
    offset_y: int,
    offset_x: int,
) -> None:
    rgb = _uint8_batch(height, width).float()
    decoded = jpeg_quantization(rgb, torch.full((4, 1, height, width), 60.0), offset_y, offset_x)
    assert decoded.shape == rgb.shape
    assert float((decoded - rgb).abs().mean()) < 8.0


def test_same_seed_same_output() -> None:
    rgb = _uint8_batch(32, 96)
    config = PhotometricAugmentationConfig()
    limits = {
        "max_softening": config.max_softening,
        "max_noise_std": config.max_noise_std,
        "min_jpeg_quality": config.min_jpeg_quality,
    }
    torch.manual_seed(3)
    first = _augment(rgb, limits, num_tiles=3, num_rows=1)
    torch.manual_seed(3)
    second = _augment(rgb, limits, num_tiles=3, num_rows=1)
    assert torch.equal(first, second)
