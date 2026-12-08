# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""DINOv2's interpolation of a learned position embedding, which encoders fine-tuned from DINOv2 were trained with."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

# DINOv2 adds this to the grid's rows and columns in the scale factors.
_OFFSET = 0.1


def resample_dino_v2_position_embedding(
    position_embedding: torch.Tensor,
    rows: int,
    columns: int,
) -> torch.Tensor:
    """
    Resamples a square position embedding with a class slot to a token grid as DINOv2 does at run time.

    Bicubic by scale factors with DINOv2's 0.1 offset and no antialiasing; timm's own resampling, to a size with
    antialiasing, gives slightly different embeddings away from the pretrained grid.

    Args:
        position_embedding: the embedding, the class token's first, [1, 1 + grid * grid, dim].
        rows: the token grid's rows.
        columns: the token grid's columns.

    Returns:
        the embedding of the class token and the rows x columns grid, [1, 1 + rows * columns, dim].
    """
    grid = math.isqrt(position_embedding.shape[1] - 1)
    if (rows, columns) == (grid, grid):
        return position_embedding
    dim = position_embedding.shape[-1]
    patches = position_embedding[:, 1:].float().reshape(1, grid, grid, dim).permute(0, 3, 1, 2)
    patches = F.interpolate(
        patches,
        scale_factor=((rows + _OFFSET) / grid, (columns + _OFFSET) / grid),
        mode="bicubic",
        antialias=False,
    )
    patches = patches.permute(0, 2, 3, 1).reshape(1, rows * columns, dim)
    return torch.cat([position_embedding[:, :1], patches.to(position_embedding.dtype)], dim=1)
