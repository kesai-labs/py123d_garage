# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI
# PositionEmbeddingSine and SinusoidalTimeEmbedding adapted from kesai-labs/lead (MIT License).

"""Sine and cosine features of scalars, grid positions and times."""

from __future__ import annotations

import math
from typing import cast

import jaxtyping as jt
import torch
import torch.nn.functional as F
from torch import nn
from typing_extensions import override

from py123d_garage.datatypes.numerics import PositiveFloat, PositiveInt


class FourierFeatures(nn.Module):
    """
    Reads every input value through sine and cosine bands whose wavelengths double every bands_per_octave bands.

    A raw value in front of a small network gives nearly the same output for nearby inputs, and a norm after the network
    keeps only the output's direction. The bands all have size one, so a norm removes nothing, and a change of a tenth
    of the shortest wavelength turns the features clearly at every operating point. The longest band tells apart what
    the shorter ones repeat. More bands per octave resolve nothing finer, but a sharp function of the input, such as
    "just above standstill", is built from fewer of them: a small network fits such functions about twice as well with
    two bands per octave as with one.
    """

    def __init__(
        self,
        shortest_wavelength: PositiveFloat,
        longest_wavelength: PositiveFloat,
        bands_per_octave: PositiveInt,
    ) -> None:
        """
        Initializes the fixed wavelengths.

        Args:
            shortest_wavelength: wavelength of the finest band, in the input's unit.
            longest_wavelength: wavelength the coarsest band reaches at least; inputs are clamped to a quarter of the
                coarsest band on each side of zero, where its sine still rises.
            bands_per_octave: bands from one wavelength to its double.

        Raises:
            ValueError: if the longest wavelength is below the shortest.
        """
        super().__init__()  # pyright: ignore[reportUnknownMemberType]
        if longest_wavelength < shortest_wavelength:
            raise ValueError(f"longest wavelength {longest_wavelength} is below the shortest {shortest_wavelength}")
        num_bands = math.ceil(math.log2(longest_wavelength / shortest_wavelength) * bands_per_octave - 1e-9) + 1
        wavelengths = shortest_wavelength * 2.0 ** (torch.arange(num_bands, dtype=torch.float64) / bands_per_octave)
        self.num_bands: int = num_bands
        self.limit: float = float(wavelengths[-1]) / 4.0
        # Not persistent: the config defines the bands, so a checkpoint loads across them only if the widths agree.
        self.register_buffer("angular_frequencies", (2.0 * math.pi / wavelengths).float(), persistent=False)

    def num_features(self, num_values: int) -> int:
        """
        Width of the features of an input.

        Args:
            num_values: values of the input.

        Returns:
            a sine and a cosine per band and value.
        """
        return 2 * self.num_bands * num_values

    @override
    def forward(
        self,
        values: jt.Float[torch.Tensor, "*batch values"],
    ) -> jt.Float[torch.Tensor, "*batch features"]:
        """
        Embeds every value as its sine and cosine bands.

        Args:
            values: the input, in the unit of the wavelengths.

        Returns:
            per value the sines of every band, then the cosines, flattened over the values.
        """
        phase = values.clamp(-self.limit, self.limit).unsqueeze(-1) * cast(torch.Tensor, self.angular_frequencies)
        return torch.cat([phase.sin(), phase.cos()], dim=-1).flatten(start_dim=-2)


class PositionEmbeddingSine(nn.Module):
    """2D sine-cosine positional embedding for BEV feature maps (DETR-style)."""

    def __init__(
        self,
        num_pos_feats: int = 64,
        temperature: int = 10000,
        normalize: bool = False,
        scale: float | None = None,
    ):
        """
        Initializes the sine positional embedding.

        Args:
            num_pos_feats: positional features per axis, half the embedding dim.
            temperature: frequency temperature of the sine embedding.
            normalize: whether to normalize coordinates to [0, scale].
            scale: coordinate scale; requires normalize, defaults to 2 * pi.
        """
        super().__init__()  # pyright: ignore[reportUnknownMemberType]
        self.num_pos_feats = num_pos_feats
        self.temperature = temperature
        self.normalize = normalize
        if scale is not None and normalize is False:
            raise ValueError("normalize should be True if scale is passed")
        if scale is None:
            scale = 2 * math.pi
        self.scale = scale

    @override
    def forward(
        self,
        tensor: jt.Float[torch.Tensor, "batch channels height width"],
    ) -> jt.Float[torch.Tensor, "batch embed height width"]:
        """
        Computes the positional embedding of a feature map.

        Args:
            tensor: feature map, used for its shape, device and dtype.

        Returns:
            positional embedding with 2 * num_pos_feats channels.
        """
        x = tensor
        bs, _, h, w = x.shape
        not_mask = torch.ones((bs, h, w), device=x.device)
        y_embed = not_mask.cumsum(1, dtype=torch.float32)
        x_embed = not_mask.cumsum(2, dtype=torch.float32)
        if self.normalize:
            eps = 1e-6
            y_embed = y_embed / (y_embed[:, -1:, :] + eps) * self.scale
            x_embed = x_embed / (x_embed[:, :, -1:] + eps) * self.scale

        dim_t = torch.arange(
            self.num_pos_feats,
            dtype=torch.float32,
            device=x.device,
        )
        dim_t = self.temperature ** (2 * (torch.div(dim_t, 2, rounding_mode="floor")) / self.num_pos_feats)

        pos_x = x_embed[:, :, :, None] / dim_t
        pos_y = y_embed[:, :, :, None] / dim_t
        pos_x = torch.stack(
            (pos_x[:, :, :, 0::2].sin(), pos_x[:, :, :, 1::2].cos()),
            dim=4,
        ).flatten(3)
        pos_y = torch.stack(
            (pos_y[:, :, :, 0::2].sin(), pos_y[:, :, :, 1::2].cos()),
            dim=4,
        ).flatten(3)
        pos = torch.cat((pos_y, pos_x), dim=3).permute(0, 3, 1, 2)
        return pos.to(tensor.dtype).contiguous()


class SinusoidalTimeEmbedding(nn.Module):
    """DDPM-style sinusoidal embedding of a scalar time, mixed by a two-layer MLP."""

    def __init__(self, embedding_dim: PositiveInt, max_period: PositiveFloat = 10_000.0) -> None:
        """
        Initializes the fixed frequencies and the mixing MLP.

        Args:
            embedding_dim: number of output features; must be even.
            max_period: ratio of the longest to the shortest wavelength.
        """
        super().__init__()  # pyright: ignore[reportUnknownMemberType]
        half_dim = embedding_dim // 2
        self.register_buffer(
            "frequencies",
            torch.exp(-math.log(max_period) * torch.arange(half_dim, dtype=torch.float32) / (half_dim - 1)),
        )
        self.projection_in = nn.Linear(embedding_dim, 4 * embedding_dim)
        self.projection_out = nn.Linear(4 * embedding_dim, embedding_dim)

        # Zero init so the embedding starts as a no-op.
        nn.init.zeros_(self.projection_out.weight)
        nn.init.zeros_(self.projection_out.bias)

    @override
    def forward(
        self,
        time: jt.Float[torch.Tensor, " steps"],
    ) -> jt.Float[torch.Tensor, "steps embedding"]:
        """
        Embeds each time as sine and cosine bands, then mixes them.

        Args:
            time: scalar time of each pose.

        Returns:
            the embedding of every time.
        """
        scaled = time[:, None] * cast(torch.Tensor, self.frequencies)[None, :]
        embedded = torch.cat([scaled.sin(), scaled.cos()], dim=-1)
        return self.projection_out(F.mish(self.projection_in(embedded)))
