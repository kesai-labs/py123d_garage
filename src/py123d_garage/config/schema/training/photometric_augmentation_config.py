# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

from __future__ import annotations

from dataclasses import dataclass, field

from py123d_garage.datatypes.numerics import NonNegativeFloat, PositiveFloat


@dataclass
class PhotometricAugmentationConfig:
    """
    Limits of the encoder traces on the training camera batch; every camera frame draws its own strength below them.

    The defaults change a frame about as much as a video encoder does (37 dB median against the input at 352 x 256).
    """

    # Largest share of a frame replaced by its resample from half the resolution, the softness of a scaled or
    # rendered source; 0 turns the softening off.
    max_softening: NonNegativeFloat = 0.3
    # Strongest grain in gray levels of 255, the sensor noise an encoder left in; 0 turns the grain off.
    max_noise_std: NonNegativeFloat = 3.0
    # Lowest JPEG quality of a frame, of 100, the texture an encoder's quantization removes; 100 turns it off.
    min_jpeg_quality: PositiveFloat = 75.0


@dataclass
class HoodSwapConfig:
    """Swapping the own vehicle's hood on the front camera for a covering one of the batch or AlpaSim's."""

    # Chance per sample that its front camera's hood is swapped.
    probability: NonNegativeFloat = 0.5
    # Chance that a swap takes one of AlpaSim's hoods instead of another sample's, when one qualifies.
    alpasim_probability: NonNegativeFloat = 0.3
    # Datasets whose vehicle type is read from the camera mounts; a log that matches no type fails.
    typed_datasets: list[str] = field(default_factory=lambda: ["physical-ai-av", "nurec"])
    # Datasets whose front camera shows no hood; they get thin donor hoods, and any other dataset fails.
    hoodless_datasets: list[str] = field(default_factory=lambda: ["nuplan", "carla"])


@dataclass
class CameraAugmentationConfig:
    """Augmentation of the camera batch during training; each policy hands over its camera layout."""

    # Apply the photometric effects: the traces of image and video encoders, drawn anew for every camera frame.
    photometric_augmentation: bool = True
    # Limits of the photometric effects.
    photometric_augmentation_config: PhotometricAugmentationConfig = field(
        default_factory=PhotometricAugmentationConfig,
    )
    # Swap the front camera's hood for another one, so the hood tells nothing about the vehicle; runs first.
    hood_swap: bool = False
    # Settings of the hood swap.
    hood_swap_config: HoodSwapConfig = field(default_factory=HoodSwapConfig)
