# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""
Weight matrices that stack the rows of several projections, as a fused query, key and value projection does.

An optimizer that treats every matrix as a whole, as Muon orthogonalizes it, would otherwise let the projection with the
largest gradient take most of the update; it takes each block as a matrix of its own.
"""

from __future__ import annotations

import torch
from torch import nn

_ROW_BLOCKS_ATTRIBUTE = "row_blocks"


def mark_row_blocks(weight: torch.Tensor, blocks: int) -> None:
    """
    Marks a weight as the given number of projections stacked along its rows, in equal blocks.

    Args:
        weight: the fused weight, its first dimension the stacked outputs.
        blocks: the projections it stacks.

    Raises:
        ValueError: if the rows do not split into that many equal blocks.
    """
    if blocks < 1 or weight.shape[0] % blocks:
        raise ValueError(f"{weight.shape[0]} rows do not split into {blocks} equal blocks")
    setattr(weight, _ROW_BLOCKS_ATTRIBUTE, blocks)


def row_blocks(module: nn.Module, weight: torch.Tensor) -> int:
    """
    The projections a weight stacks along its rows.

    Args:
        module: the module that owns the weight directly.
        weight: the weight.

    Returns:
        3 for a MultiheadAttention's in_proj_weight (query, key and value), the marked blocks, or 1.
    """
    if isinstance(module, nn.MultiheadAttention) and weight is module.in_proj_weight:
        return 3
    return int(getattr(weight, _ROW_BLOCKS_ATTRIBUTE, 1))
