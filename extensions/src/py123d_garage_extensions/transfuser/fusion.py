# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""TransFuser's fusion residual kernel, x + bilinear_upsample(grid) in one pass, with its fake implementation and autograd."""

from __future__ import annotations

from typing import cast

import jaxtyping as jt
import torch
from torch import Tensor

from py123d_garage.policy.transfuser.bev_encoder import upsample_add as garage_upsample_add
from py123d_garage_extensions.cuda_ops import unsupported_reason
from py123d_garage_extensions.registry import kernel

_ops = torch.ops.py123d_garage_extensions
# Channels per thread of the kernels.
_VECTOR = 8


def fusion_upsample_add(
    x: jt.Float[Tensor, "batch channels height width"],
    grid: jt.Float[Tensor, "batch channels grid_height grid_width"],
) -> jt.Float[Tensor, "batch channels height width"]:
    """
    Computes x + F.interpolate(grid, size=x.shape[2:], mode="bilinear", align_corners=False) in fp32 arithmetic.

    Args:
        x: the channels-last bf16 map, channels a multiple of 8.
        grid: the channels-last bf16 grid.

    Returns:
        the channels-last bf16 sum.
    """
    return _ops.fusion_upsample_add(x, grid)


@torch.library.register_fake("py123d_garage_extensions::fusion_upsample_add")
def _(x: Tensor, grid: Tensor) -> Tensor:
    """Fake fusion_upsample_add: the channels-last sum."""
    return torch.empty_like(x, memory_format=torch.channels_last)


@torch.library.register_fake("py123d_garage_extensions::fusion_upsample_add_backward")
def _(grad: Tensor, grid_height: int, grid_width: int) -> Tensor:
    """Fake fusion_upsample_add_backward: the channels-last gradient of the grid."""
    return grad.new_empty(grad.shape[0], grad.shape[1], grid_height, grid_width).contiguous(
        memory_format=torch.channels_last,
    )


def _setup_context(ctx: torch.autograd.function.FunctionCtx, inputs: tuple[object, ...], output: object) -> None:
    """Keeps the grid's size for the backward."""
    grid = cast(Tensor, inputs[1])
    ctx.grid_size = (grid.shape[2], grid.shape[3])  # pyright: ignore[reportAttributeAccessIssue]


def _backward(ctx: torch.autograd.function.FunctionCtx, grad: Tensor) -> tuple[Tensor, Tensor | None]:
    """The gradient passes to x unchanged and sums back onto the grid."""
    grid_height, grid_width = ctx.grid_size  # pyright: ignore[reportAttributeAccessIssue]
    if not ctx.needs_input_grad[1]:  # pyright: ignore[reportAttributeAccessIssue]
        return grad, None
    grad = grad.contiguous(memory_format=torch.channels_last)
    return grad, _ops.fusion_upsample_add_backward(grad, grid_height, grid_width)


torch.library.register_autograd(
    "py123d_garage_extensions::fusion_upsample_add",
    _backward,
    setup_context=_setup_context,
)


def _supports_upsample_add(x: Tensor, grid: Tensor) -> bool | str:
    """
    Whether fusion_upsample_add runs a call: bf16 autocast on a GPU that runs it, a channels-last map with channels
    a multiple of 8 and a bf16 grid of the map's batch.

    Args:
        x: the map.
        grid: the grid to up-sample onto x.

    Returns:
        True, or the reason it does not.
    """
    if not (x.is_cuda and torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16):
        return "needs bf16 autocast on CUDA"
    if x.dtype != torch.bfloat16 or x.shape[1] % _VECTOR or not x.is_contiguous(memory_format=torch.channels_last):
        return (
            f"needs a bf16 channels-last map with channels a multiple of {_VECTOR}; got {x.dtype}, "
            f"{x.shape[1]} channels, channels-last {x.is_contiguous(memory_format=torch.channels_last)}"
        )
    if grid.dtype != torch.bfloat16:
        # The kernel rounds the grid and its gradient to bf16; native torch keeps such a grid's dtype.
        return f"needs a bf16 grid; got {grid.dtype}"
    if x.shape[:2] != grid.shape[:2]:
        return f"map and grid differ in batch or channels: {tuple(x.shape[:2])} and {tuple(grid.shape[:2])}"
    if x.shape[2:] == grid.shape[2:]:
        return "the grid is at the map's size already"
    reason = unsupported_reason("fusion_upsample_add", x.device)
    return True if reason is None else reason


@kernel(garage_upsample_add, supports=_supports_upsample_add)
def upsample_add(
    x: jt.Float[Tensor, "batch channels height width"],
    grid: jt.Float[Tensor, "batch channels grid_height grid_width"],
) -> jt.Float[Tensor, "batch channels height width"]:
    """
    The bilinear up-sample and residual add of a fusion stage as one fusion_upsample_add launch.

    Args:
        x: the map.
        grid: the grid to up-sample onto x.

    Returns:
        the sum.
    """
    return fusion_upsample_add(x, grid.contiguous(memory_format=torch.channels_last))
