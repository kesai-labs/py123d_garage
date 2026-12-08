# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""
Triton kernels of the multi-scale deformable sampling, forward and backward, one launch over every level.

One program samples a block of queries of one (batch, head) through all levels and points; the levels' flattened starts
and shapes come from a small table, so any number of levels, heads, channels and points runs from the same kernel, and
a mask skips the queries whose output the caller drops. One launch rather than one per level matters under
torch.compile, which functionalizes every launch of a user Triton kernel: a launch per level copied the value, the
gradients and the outputs once per level. The value gradient goes through vector atomics at their throughput: summing a
small level's gradient in registers as a one-hot matrix product instead was slower on every level of the CVPR shapes.
"""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportUnknownParameterType=false, reportMissingParameterType=false, reportUnknownLambdaType=false, reportGeneralTypeIssues=false

from __future__ import annotations

import functools
from typing import Any

import torch
from torch import Tensor

from py123d_garage.policy.bevformer.bev_encoder import multi_scale_deformable_attention
from py123d_garage_extensions.registry import kernel

# Elements of the [queries, channels] tile one program samples, which sets its block of queries.
TILE_ELEMENTS = 2048
NUM_WARPS = 8

# Each level's flattened start, height and width, per spatial shapes and device: built once, so that no step copies
# the table to the GPU, which a CUDA graph could not record.
_LEVEL_TABLES: dict[tuple[tuple[tuple[int, int], ...], torch.device], Tensor] = {}


def _next_power_of_2(number: int) -> int:
    """The smallest power of two from 16 that is at least number."""
    return max(16, 1 << (number - 1).bit_length())


def _level_table(spatial_shapes: list[tuple[int, int]], device: torch.device) -> Tensor:
    """
    The levels' flattened starts, heights and widths as one int32 tensor, three entries per level.

    Args:
        spatial_shapes: height and width of each level, in the order the levels are flattened.
        device: where the kernels run.

    Returns:
        the table on the device.
    """
    key = (tuple(spatial_shapes), device)
    table = _LEVEL_TABLES.get(key)
    if table is None:
        entries: list[int] = []
        start = 0
        for height, width in spatial_shapes:
            entries += [start, height, width]
            start += height * width
        table = torch.tensor(entries, dtype=torch.int32, device=device)
        _LEVEL_TABLES[key] = table
    return table


@functools.cache
def register_deformable_sampling_ops() -> None:
    """
    Builds the Triton kernels and registers them with their autograd as torch.ops.py123d_garage.deformable_sampling on
    first use, so the package imports without triton; the op takes the value, the sampling locations, the attention
    weights, an optional mask of the queries to sample and the level table of _level_table.
    """
    import triton
    import triton.language as tl
    from torch.library import triton_op, wrap_triton

    # Inductor compiles the kernels from their own source, without the closure they are defined in, so they call no
    # @triton.jit helpers of this function.
    @triton.jit
    def forward_kernel(
        value_ptr,
        location_ptr,
        weight_ptr,
        active_ptr,
        level_ptr,
        output_ptr,
        num_queries,
        num_values,
        HEADS: tl.constexpr,
        CHANNELS: tl.constexpr,
        BLOCK_CHANNELS: tl.constexpr,
        LEVELS: tl.constexpr,
        POINTS: tl.constexpr,
        HAS_ACTIVE: tl.constexpr,
        BLOCK_QUERIES: tl.constexpr,
    ):
        batch_head = tl.program_id(1)
        batch = (batch_head // HEADS).to(tl.int64)
        head = batch_head % HEADS
        queries = tl.program_id(0) * BLOCK_QUERIES + tl.arange(0, BLOCK_QUERIES)
        in_range = queries < num_queries
        query_mask = in_range
        if HAS_ACTIVE:
            query_mask = in_range & (tl.load(active_ptr + batch * num_queries + queries, mask=in_range, other=0) != 0)
        channels = tl.arange(0, BLOCK_CHANNELS)
        channel_mask = channels < CHANNELS
        value_base = value_ptr + batch * num_values * HEADS * CHANNELS + head * CHANNELS + channels[None, :]
        sample_base = ((batch * num_queries + queries) * HEADS + head) * (LEVELS * POINTS)
        accumulator = tl.zeros((BLOCK_QUERIES, BLOCK_CHANNELS), dtype=tl.float32)
        for level in tl.static_range(LEVELS):
            level_start = tl.load(level_ptr + 3 * level)
            height = tl.load(level_ptr + 3 * level + 1)
            width = tl.load(level_ptr + 3 * level + 2)
            for point in tl.static_range(POINTS):
                sample = sample_base + level * POINTS + point
                weight = tl.load(weight_ptr + sample, mask=query_mask, other=0.0).to(tl.float32)
                x = tl.load(location_ptr + 2 * sample, mask=query_mask, other=0.0).to(tl.float32) * width - 0.5
                y = tl.load(location_ptr + 2 * sample + 1, mask=query_mask, other=0.0).to(tl.float32) * height - 0.5
                x_floor = tl.floor(x)
                y_floor = tl.floor(y)
                x_fraction = x - x_floor
                y_fraction = y - y_floor
                x0 = x_floor.to(tl.int32)
                y0 = y_floor.to(tl.int32)
                for corner in tl.static_range(4):
                    x_corner = x0 + corner % 2
                    y_corner = y0 + corner // 2
                    corner_weight = (x_fraction if corner % 2 else 1.0 - x_fraction) * (
                        y_fraction if corner // 2 else 1.0 - y_fraction
                    )
                    inside = query_mask & (x_corner >= 0) & (x_corner < width) & (y_corner >= 0) & (y_corner < height)
                    row = (level_start + y_corner * width + x_corner).to(tl.int64) * (HEADS * CHANNELS)
                    corner_value = tl.load(
                        value_base + row[:, None],
                        mask=inside[:, None] & channel_mask[None, :],
                        other=0.0,
                    )
                    accumulator += (weight * corner_weight)[:, None] * corner_value.to(tl.float32)
        output = output_ptr + ((batch * num_queries + queries) * HEADS + head)[:, None] * CHANNELS + channels[None, :]
        tl.store(output, accumulator, mask=in_range[:, None] & channel_mask[None, :])

    @triton.jit
    def backward_kernel(
        value_ptr,
        location_ptr,
        weight_ptr,
        active_ptr,
        level_ptr,
        grad_output_ptr,
        grad_value_ptr,
        grad_location_ptr,
        grad_weight_ptr,
        num_queries,
        num_values,
        HEADS: tl.constexpr,
        CHANNELS: tl.constexpr,
        BLOCK_CHANNELS: tl.constexpr,
        LEVELS: tl.constexpr,
        POINTS: tl.constexpr,
        HAS_ACTIVE: tl.constexpr,
        BLOCK_QUERIES: tl.constexpr,
    ):
        batch_head = tl.program_id(1)
        batch = (batch_head // HEADS).to(tl.int64)
        head = batch_head % HEADS
        queries = tl.program_id(0) * BLOCK_QUERIES + tl.arange(0, BLOCK_QUERIES)
        in_range = queries < num_queries
        query_mask = in_range
        if HAS_ACTIVE:
            query_mask = in_range & (tl.load(active_ptr + batch * num_queries + queries, mask=in_range, other=0) != 0)
        channels = tl.arange(0, BLOCK_CHANNELS)
        channel_mask = channels < CHANNELS
        value_offset = batch * num_values * HEADS * CHANNELS + head * CHANNELS + channels[None, :]
        sample_base = ((batch * num_queries + queries) * HEADS + head) * (LEVELS * POINTS)
        # Zero for a query that does not sample, like its weight below, so its gradients come out zero.
        grad_output = tl.load(
            grad_output_ptr + ((batch * num_queries + queries) * HEADS + head)[:, None] * CHANNELS + channels[None, :],
            mask=query_mask[:, None] & channel_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        for level in tl.static_range(LEVELS):
            level_start = tl.load(level_ptr + 3 * level)
            height = tl.load(level_ptr + 3 * level + 1)
            width = tl.load(level_ptr + 3 * level + 2)
            for point in tl.static_range(POINTS):
                sample = sample_base + level * POINTS + point
                weight = tl.load(weight_ptr + sample, mask=query_mask, other=0.0).to(tl.float32)
                x = tl.load(location_ptr + 2 * sample, mask=query_mask, other=0.0).to(tl.float32) * width - 0.5
                y = tl.load(location_ptr + 2 * sample + 1, mask=query_mask, other=0.0).to(tl.float32) * height - 0.5
                x_floor = tl.floor(x)
                y_floor = tl.floor(y)
                x_fraction = x - x_floor
                y_fraction = y - y_floor
                x0 = x_floor.to(tl.int32)
                y0 = y_floor.to(tl.int32)
                sampled = tl.zeros((BLOCK_QUERIES, BLOCK_CHANNELS), dtype=tl.float32)
                slope_x = tl.zeros((BLOCK_QUERIES, BLOCK_CHANNELS), dtype=tl.float32)
                slope_y = tl.zeros((BLOCK_QUERIES, BLOCK_CHANNELS), dtype=tl.float32)
                for corner in tl.static_range(4):
                    x_corner = x0 + corner % 2
                    y_corner = y0 + corner // 2
                    x_weight = x_fraction if corner % 2 else 1.0 - x_fraction
                    y_weight = y_fraction if corner // 2 else 1.0 - y_fraction
                    x_sign = 1.0 if corner % 2 else -1.0
                    y_sign = 1.0 if corner // 2 else -1.0
                    inside = query_mask & (x_corner >= 0) & (x_corner < width) & (y_corner >= 0) & (y_corner < height)
                    corner_mask = inside[:, None] & channel_mask[None, :]
                    row = (level_start + y_corner * width + x_corner).to(tl.int64)[:, None] * (HEADS * CHANNELS)
                    corner_value = tl.load(value_ptr + value_offset + row, mask=corner_mask, other=0.0).to(tl.float32)
                    sampled += (x_weight * y_weight)[:, None] * corner_value
                    slope_x += (x_sign * y_weight)[:, None] * corner_value
                    slope_y += (y_sign * x_weight)[:, None] * corner_value
                    tl.atomic_add(
                        grad_value_ptr + value_offset + row,
                        (weight * x_weight * y_weight)[:, None] * grad_output,
                        mask=corner_mask,
                        sem="relaxed",
                    )
                tl.store(grad_weight_ptr + sample, tl.sum(grad_output * sampled, axis=1), mask=in_range)
                tl.store(
                    grad_location_ptr + 2 * sample,
                    weight * width * tl.sum(grad_output * slope_x, axis=1),
                    mask=in_range,
                )
                tl.store(
                    grad_location_ptr + 2 * sample + 1,
                    weight * height * tl.sum(grad_output * slope_y, axis=1),
                    mask=in_range,
                )

    def launch_arguments(value: Tensor, locations: Tensor, levels: Tensor, has_active: bool) -> dict[str, Any]:
        """The launch arguments both kernels share."""
        _, num_values, num_heads, head_channels = value.shape
        return {
            "num_queries": locations.shape[1],
            "num_values": num_values,
            "HEADS": num_heads,
            "CHANNELS": head_channels,
            "BLOCK_CHANNELS": _next_power_of_2(head_channels),
            "LEVELS": levels.shape[0] // 3,
            "POINTS": locations.shape[4],
            "HAS_ACTIVE": has_active,
            "BLOCK_QUERIES": min(128, max(16, TILE_ELEMENTS // _next_power_of_2(head_channels))),
            "num_warps": NUM_WARPS,
        }

    def launch_grid(locations: Tensor, arguments: dict[str, Any]) -> tuple[int, int]:
        """A program per block of queries of every (batch, head)."""
        batch, num_queries, num_heads = locations.shape[:3]
        return (triton.cdiv(num_queries, arguments["BLOCK_QUERIES"]), batch * num_heads)

    @triton_op("py123d_garage::deformable_sampling", mutates_args=())
    def deformable_sampling(
        value: Tensor,
        locations: Tensor,
        weights: Tensor,
        active: Tensor | None,
        levels: Tensor,
    ) -> Tensor:
        batch, num_queries, num_heads = locations.shape[:3]
        output = value.new_empty((batch, num_queries, num_heads, value.shape[3]), dtype=torch.float32)
        arguments = launch_arguments(value, locations, levels, active is not None)
        # Without a mask the kernel never reads the active pointer, which then only needs to be a tensor.
        wrap_triton(forward_kernel)[launch_grid(locations, arguments)](
            value,
            locations,
            weights,
            weights if active is None else active,
            levels,
            output,
            **arguments,
        )
        return output.flatten(2)

    @triton_op("py123d_garage::deformable_sampling_backward", mutates_args=())
    def deformable_sampling_backward(
        grad_output: Tensor,
        value: Tensor,
        locations: Tensor,
        weights: Tensor,
        active: Tensor | None,
        levels: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        grad_value = torch.zeros_like(value, dtype=torch.float32)
        grad_locations = torch.empty_like(locations, dtype=torch.float32)
        grad_weights = torch.empty_like(weights, dtype=torch.float32)
        arguments = launch_arguments(value, locations, levels, active is not None)
        wrap_triton(backward_kernel)[launch_grid(locations, arguments)](
            value,
            locations,
            weights,
            weights if active is None else active,
            levels,
            grad_output.contiguous(),
            grad_value,
            grad_locations,
            grad_weights,
            **arguments,
        )
        return grad_value.to(value.dtype), grad_locations.to(locations.dtype), grad_weights.to(weights.dtype)

    def setup_context(ctx: Any, inputs: tuple[Any, ...], output: Tensor) -> None:
        value, locations, weights, active, levels = inputs
        ctx.save_for_backward(value, locations, weights, active, levels)

    def backward(ctx: Any, grad_output: Tensor) -> tuple[Tensor, Tensor, Tensor, None, None]:
        value, locations, weights, active, levels = ctx.saved_tensors
        grad_value, grad_locations, grad_weights = deformable_sampling_backward(
            grad_output.reshape(*grad_output.shape[:2], value.shape[2], value.shape[3]),
            value,
            locations,
            weights,
            active,
            levels,
        )
        return grad_value, grad_locations, grad_weights, None, None

    deformable_sampling.register_autograd(  # pyright: ignore[reportFunctionMemberAccess]
        backward,
        setup_context=setup_context,
    )


def fused_deformable_sampling(
    value: Tensor,
    spatial_shapes: list[tuple[int, int]],
    sampling_locations: Tensor,
    attention_weights: Tensor,
    query_active: Tensor | None = None,
) -> Tensor:
    """
    Runs multi_scale_deformable_attention through the Triton kernels.

    Args:
        value: the flattened feature maps of all levels, split into heads.
        spatial_shapes: height and width of each level, in the order the levels are flattened.
        sampling_locations: normalized (x, y) sampling locations, [0, 1] inside the map.
        attention_weights: weight of each sample.
        query_active: per query of each batch entry, whether it samples; the others get zero output and gradients,
            which only holds where the caller ignores their output. None samples every query.

    Returns:
        the weighted samples in fp32, heads concatenated.
    """
    if not torch.compiler.is_compiling():
        register_deformable_sampling_ops()
    return torch.ops.py123d_garage.deformable_sampling(
        value.contiguous(),
        sampling_locations.contiguous(),
        attention_weights.contiguous(),
        None if query_active is None else query_active.contiguous(),
        _level_table(spatial_shapes, value.device),
    )


@kernel(multi_scale_deformable_attention, supports=lambda value, *_args, **_kwargs: value.is_cuda or "needs CUDA")
def deformable_sampling_triton(
    value: Tensor,
    spatial_shapes: list[tuple[int, int]],
    sampling_locations: Tensor,
    attention_weights: Tensor,
    query_active: Tensor | None = None,
) -> Tensor:
    """
    multi_scale_deformable_attention through the Triton kernels: one launch over every level, any shape.

    Args:
        value: the flattened feature maps of all levels, split into heads.
        spatial_shapes: height and width of each level, in the order the levels are flattened.
        sampling_locations: normalized (x, y) sampling locations, [0, 1] inside the map.
        attention_weights: weight of each sample.
        query_active: per query of each batch entry, whether it samples; None samples every query.

    Returns:
        the weighted samples in fp32, heads concatenated.
    """
    return fused_deformable_sampling(value, spatial_shapes, sampling_locations, attention_weights, query_active)
