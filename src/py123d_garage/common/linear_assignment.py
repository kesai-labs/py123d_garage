# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI
# Ported from kesai-labs/lead-dev, branch dev-v2.0.0, lead/common/kernels/linear_assignment.py.

"""Exact minimum-cost assignment of a batch of cost matrices, like scipy's linear_sum_assignment per matrix."""

from __future__ import annotations

from typing import cast

import jaxtyping as jt
import numpy as np
import numpy.typing as npt
import torch
from scipy.optimize import linear_sum_assignment

from py123d_garage.common.kernelizable import kernelizable


@kernelizable
@torch.compiler.disable  # pyright: ignore[reportUnknownMemberType]
def batched_linear_assignment(
    cost: jt.Float[torch.Tensor, "matrices rows columns"],
    num_real_rows: jt.Int[torch.Tensor, " matrices"] | None = None,
) -> tuple[jt.Int64[torch.Tensor, "matrices pairs"], jt.Int64[torch.Tensor, "matrices pairs"]]:
    """
    Solves the minimum-cost assignment of every matrix with scipy, on the host.

    A CUDA graph cannot record the host round trip, so a recorded training step needs the kernel
    py123d_garage_extensions has for this function. Among assignments of equal total cost any one may come back.

    With num_real_rows, only a matrix's leading rows are solved and the others are padding, whose cost must be the same
    for every column (a padded label slot): they take the columns the real rows leave, in increasing order. A padding
    row that only fills makes the solve far cheaper, since a square matrix's last rows search the longest paths.

    Args:
        cost: the cost matrices, without infinite or NaN entries.
        num_real_rows: per matrix, how many leading rows are real; needs rows <= columns. None solves every row.

    Returns:
        the row and the column indices of the min(rows, columns) assigned pairs of every matrix, rows increasing.

    Raises:
        RuntimeError: if called while a CUDA graph is recorded.
        ValueError: if num_real_rows is given for matrices with more rows than columns.
    """
    if cost.is_cuda and torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "batched_linear_assignment solves on the host, which the recorded training step cannot do: the "
            "py123d_garage_extensions kernel is not active (use_extensions off, the package not installed, or its "
            "check failed, see the 'Extensions:' log lines and extensions_report.json).",
        )
    matrices = cast(npt.NDArray[np.float32], cost.detach().float().cpu().numpy())  # pyright: ignore[reportUnknownMemberType]
    if num_real_rows is None:
        solved = np.stack([np.stack(linear_sum_assignment(matrix)) for matrix in matrices])  # pyright: ignore[reportUnknownMemberType]
    else:
        num_rows, num_columns = cost.shape[1:]
        if num_rows > num_columns:
            raise ValueError(f"num_real_rows needs rows <= columns, got {num_rows} x {num_columns}")
        solved = np.empty((len(matrices), 2, num_rows), dtype=np.int64)
        real_rows = cast(list[int], num_real_rows.clamp(0, num_rows).tolist())  # pyright: ignore[reportUnknownMemberType]
        for matrix, real, out in zip(matrices, real_rows, solved, strict=True):
            _, columns = linear_sum_assignment(matrix[:real])  # pyright: ignore[reportUnknownMemberType]
            left = np.setdiff1d(np.arange(num_columns), columns)
            out[0] = np.arange(num_rows)
            out[1] = np.concatenate([columns, left[: num_rows - real]])
    rows = torch.from_numpy(solved[:, 0]).to(cost.device)  # pyright: ignore[reportUnknownMemberType]
    columns = torch.from_numpy(solved[:, 1]).to(cost.device)  # pyright: ignore[reportUnknownMemberType]
    return rows, columns
