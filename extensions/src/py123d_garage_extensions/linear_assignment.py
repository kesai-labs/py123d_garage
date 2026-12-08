# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI
# Ported from kesai-labs/lead-dev, branch dev-v2.0.0, lead/common/kernels/linear_assignment.py.

"""
Triton kernel of batched_linear_assignment: the Hungarian algorithm by shortest augmenting paths, one program per cost
matrix, without a host round trip, so a recorded training step can contain the matching.
"""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportUnknownParameterType=false, reportMissingParameterType=false, reportUnknownLambdaType=false, reportGeneralTypeIssues=false

from __future__ import annotations

import functools

import torch
from torch import Tensor

from py123d_garage.common.linear_assignment import batched_linear_assignment
from py123d_garage_extensions.registry import Support, kernel

# Largest block of columns, the dummy column 0 included, the kernel runs with; the block is the next power of two
# above a matrix's columns. A program compares every column with every row, so its working set grows with the square
# of the block.
MAX_BLOCK = 256
# Largest difference of a matrix's total assigned cost between the kernel and scipy, relative to the costs' magnitude.
_COST_TOLERANCE = 1e-5


@functools.cache
def register_assignment_op() -> None:
    """
    Builds the Triton kernel and registers it as torch.ops.py123d_garage.assign_columns on first use, so the package
    imports without triton; the op takes finite fp32 cost matrices with rows <= columns < MAX_BLOCK and the number of
    real rows per matrix, and returns the column assigned to every row: the real rows' optimal columns, the padding
    rows the columns left over in increasing order.
    """
    import triton
    import triton.language as tl
    from torch.library import triton_op, wrap_triton

    @triton.jit
    def assignment_kernel(
        cost_ptr,
        num_real_rows_ptr,
        assigned_columns_ptr,
        stride_batch,
        stride_row,
        stride_column,
        num_rows,
        num_columns,
        BLOCK: tl.constexpr,
    ):
        # Rows and columns are 1-based with a dummy 0, as in the textbook formulation: matched_row[j] is the row
        # assigned to column j, and the two potentials are the duals.
        matrix = tl.program_id(0)
        cost_base = cost_ptr + matrix * stride_batch
        indices = tl.arange(0, BLOCK)
        real_column = (indices >= 1) & (indices <= num_columns)
        inf = float("inf")
        row_potential = tl.zeros([BLOCK], dtype=tl.float32)
        column_potential = tl.zeros([BLOCK], dtype=tl.float32)
        matched_row = tl.zeros([BLOCK], dtype=tl.int32)
        previous_column = tl.zeros([BLOCK], dtype=tl.int32)
        num_real = tl.minimum(tl.maximum(tl.load(num_real_rows_ptr + matrix).to(tl.int32), 0), num_rows)
        for row in range(1, num_real + 1):
            matched_row = tl.where(indices == 0, row, matched_row)
            column = tl.full([], 0, tl.int32)
            min_slack = tl.full([BLOCK], inf, tl.float32)
            visited = tl.zeros([BLOCK], dtype=tl.int32)
            searching = tl.full([], 1, tl.int32)
            while searching == 1:
                visited = tl.where(indices == column, 1, visited)
                current_row = tl.sum(tl.where(indices == column, matched_row, 0))
                current_row_potential = tl.sum(tl.where(indices == current_row, row_potential, 0.0))
                costs = tl.load(
                    cost_base + (current_row - 1) * stride_row + (indices - 1) * stride_column,
                    mask=real_column,
                    other=inf,
                ).to(tl.float32)
                slack = costs - current_row_potential - column_potential
                open_column = real_column & (visited == 0)
                improved = open_column & (slack < min_slack)
                min_slack = tl.where(improved, slack, min_slack)
                previous_column = tl.where(improved, column, previous_column)
                candidates = tl.where(open_column, min_slack, inf)
                delta = tl.min(candidates, axis=0)
                next_column = tl.argmin(candidates, axis=0).to(tl.int32)
                # A row's potential moves when a visited column is matched to it.
                row_reached = (
                    tl.max(((matched_row[None, :] == indices[:, None]) & (visited[None, :] == 1)).to(tl.int32), axis=1)
                    == 1
                )
                row_potential = tl.where(row_reached, row_potential + delta, row_potential)
                column_potential = tl.where(visited == 1, column_potential - delta, column_potential)
                min_slack = tl.where(visited == 1, min_slack, min_slack - delta)
                column = next_column
                next_matched_row = tl.sum(tl.where(indices == column, matched_row, 0))
                searching = tl.where(next_matched_row == 0, 0, 1)
            while column != 0:
                prior = tl.sum(tl.where(indices == column, previous_column, 0))
                prior_row = tl.sum(tl.where(indices == prior, matched_row, 0))
                matched_row = tl.where(indices == column, prior_row, matched_row)
                column = prior
        assigned = tl.max(
            tl.where((matched_row[None, :] == indices[:, None]) & real_column[None, :], indices[None, :], 0),
            axis=1,
        )
        real_row = (indices >= 1) & (indices <= num_real)
        tl.store(assigned_columns_ptr + matrix * num_rows + (indices - 1), assigned - 1, mask=real_row)
        # The padding rows take the free columns in increasing order.
        free = real_column & (matched_row == 0)
        padding_row = num_real + tl.cumsum(free.to(tl.int32), axis=0)
        tl.store(
            assigned_columns_ptr + matrix * num_rows + (padding_row - 1),
            indices - 1,
            mask=free & (padding_row <= num_rows),
        )

    @triton_op("py123d_garage::assign_columns", mutates_args=())
    def assign_columns(cost: Tensor, num_real_rows: Tensor) -> Tensor:
        num_matrices, num_rows, num_columns = cost.shape
        assigned_columns = torch.empty((num_matrices, num_rows), dtype=torch.int32, device=cost.device)
        wrap_triton(assignment_kernel)[(num_matrices,)](
            cost,
            num_real_rows,
            assigned_columns,
            cost.stride(0),
            cost.stride(1),
            cost.stride(2),
            num_rows,
            num_columns,
            BLOCK=triton.next_power_of_2(num_columns + 1),
        )
        return assigned_columns


def _supports(cost: Tensor, num_real_rows: Tensor | None = None) -> Support:
    """
    Whether the kernel takes the matrices.

    Args:
        cost: the cost matrices.
        num_real_rows: the real rows per matrix, or None.

    Returns:
        True, or the reason it declines.
    """
    if not cost.is_cuda:
        return "needs CUDA"
    if max(cost.shape[1], cost.shape[2]) >= MAX_BLOCK:
        return f"more than {MAX_BLOCK - 1} rows or columns"
    if num_real_rows is not None and cost.shape[1] > cost.shape[2]:
        return "num_real_rows with more rows than columns"
    return True


def _same_assignment(
    result: tuple[Tensor, Tensor],
    native: tuple[Tensor, Tensor],
    cost: Tensor,
    num_real_rows: Tensor | None = None,
) -> str | None:
    """
    Compares two assignments by what makes them right: each pairs every row of the shorter side once and reaches the
    same total cost over the real rows; among ties the pairs themselves may differ.

    Args:
        result: the kernel's row and column indices.
        native: scipy's row and column indices.
        cost: the cost matrices.
        num_real_rows: the real rows per matrix, or None for all.

    Returns:
        None where the kernel's assignment is as good as scipy's, else what differs.
    """
    rows, columns = result
    native_rows, native_columns = native
    if rows.shape != native_rows.shape or not torch.equal(rows, native_rows):
        return "the assigned rows differ from scipy's"
    if (columns.sort(dim=1).values.diff(dim=1) == 0).any() or columns.min() < 0 or columns.max() >= cost.shape[2]:
        return "a column is assigned twice or lies outside the matrix"
    matrices = torch.arange(cost.shape[0], device=cost.device)[:, None]
    real = rows < num_real_rows[:, None] if num_real_rows is not None else torch.ones_like(rows, dtype=torch.bool)
    total = (cost.double()[matrices, rows, columns] * real).sum(dim=1)
    native_total = (cost.double()[matrices, native_rows, native_columns] * real).sum(dim=1)
    error = float((total - native_total).abs().max())
    allowed = _COST_TOLERANCE * float(cost.abs().sum(dim=(1, 2)).max().clamp(min=1e-6))
    if error > allowed:
        return f"total cost {error:.2e} from scipy's (allowed {allowed:.2e})"
    return None


@kernel(batched_linear_assignment, supports=_supports, same_result=_same_assignment)
def linear_assignment_triton(cost: Tensor, num_real_rows: Tensor | None = None) -> tuple[Tensor, Tensor]:
    """
    batched_linear_assignment as one Triton program per matrix.

    Args:
        cost: the cost matrices, without infinite or NaN entries, which the kernel would never finish on.
        num_real_rows: per matrix, how many leading rows are real, the others padding; needs rows <= columns.

    Returns:
        the row and the column indices of the min(rows, columns) assigned pairs of every matrix, rows increasing.
    """
    if not torch.compiler.is_compiling():
        register_assignment_op()
    num_matrices, num_rows, num_columns = cost.shape
    transposed = num_rows > num_columns
    if transposed:
        cost = cost.transpose(1, 2)
        num_rows = num_columns
    if num_real_rows is None:
        num_real_rows = torch.full((num_matrices,), num_rows, dtype=torch.int32, device=cost.device)
    columns = torch.ops.py123d_garage.assign_columns(
        cost.detach().float(),
        num_real_rows.to(device=cost.device, dtype=torch.int32),
    ).long()
    rows = torch.arange(num_rows, device=cost.device).expand(num_matrices, -1)
    if not transposed:
        return rows, columns
    order = torch.argsort(columns, dim=1)
    return columns.gather(1, order), rows.gather(1, order)
