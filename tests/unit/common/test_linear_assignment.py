# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI
# Ported from kesai-labs/lead-dev, branch dev-v2.0.0, lead/tests/unittests/common/test_linear_assignment.py.
"""The batched assignment reaches scipy's minimum cost on the host path."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from scipy.optimize import linear_sum_assignment

from py123d_garage.common.linear_assignment import batched_linear_assignment


def _check(cost: torch.Tensor) -> None:
    rows, columns = batched_linear_assignment(cost)
    num_pairs = min(cost.shape[1], cost.shape[2])
    assert rows.shape == columns.shape == (cost.shape[0], num_pairs)
    for matrix_rows, matrix_columns in zip(rows, columns, strict=True):
        assert torch.equal(matrix_rows, torch.sort(matrix_rows).values)
        assert len(set(matrix_rows.tolist())) == num_pairs
        assert len(set(matrix_columns.tolist())) == num_pairs
    batch = torch.arange(cost.shape[0])[:, None]
    totals = cost.double()[batch, rows, columns].sum(dim=1).numpy()
    expected = np.array([matrix[linear_sum_assignment(matrix)].sum() for matrix in cost.double().numpy()])
    np.testing.assert_allclose(totals, expected, rtol=1e-5, atol=1e-4)


# 90 is the box head's max_num_boxes, 255 the most columns the extension's kernel takes.
@pytest.mark.parametrize("size", [1, 2, 7, 20, 31, 63, 64, 90, 127, 255])
def test_random_square_matches_scipy(size: int) -> None:
    generator = torch.Generator().manual_seed(size)
    cost = torch.rand(8, size, size, generator=generator)
    _check(cost)


@pytest.mark.parametrize(("num_rows", "num_columns"), [(5, 20), (20, 5), (1, 30), (17, 18), (40, 90), (90, 40)])
def test_rectangular_matches_scipy(num_rows: int, num_columns: int) -> None:
    generator = torch.Generator().manual_seed(num_rows * 100 + num_columns)
    cost = torch.randn(16, num_rows, num_columns, generator=generator)
    _check(cost)


def test_ties_reach_the_optimal_cost() -> None:
    generator = torch.Generator().manual_seed(0)
    cost = torch.randint(0, 3, (64, 20, 20), generator=generator).float()
    _check(cost)


def test_padding_columns_of_one_cost_leave_the_real_matching() -> None:
    """The DETR decoder's case: 90 queries, a few boxes, the other slots at cost zero for every query."""
    generator = torch.Generator().manual_seed(0)
    cost = torch.rand(4, 90, 90, generator=generator)
    cost[:, :, 7:] = 0.0
    _, columns = batched_linear_assignment(cost)
    for matrix, matrix_columns in zip(cost, columns, strict=True):
        queries, boxes = linear_sum_assignment(matrix[:, :7].numpy())
        assert matrix_columns[queries].tolist() == boxes.tolist()


@pytest.mark.parametrize("num_rows", [5, 90])
def test_real_rows_are_solved_and_padding_rows_take_the_columns_left(num_rows: int) -> None:
    generator = torch.Generator().manual_seed(num_rows)
    cost = torch.rand(6, num_rows, 90, generator=generator)
    num_real_rows = torch.tensor([0, 1, 2, 3, num_rows - 1, num_rows]).clamp(max=num_rows)
    rows, columns = batched_linear_assignment(cost, num_real_rows)
    assert torch.equal(rows, torch.arange(num_rows).expand(6, -1))
    for matrix, real, matrix_columns in zip(cost, num_real_rows.tolist(), columns, strict=True):
        assert len(set(matrix_columns.tolist())) == num_rows
        expected = matrix[:real].numpy()[linear_sum_assignment(matrix[:real].numpy())].sum()
        np.testing.assert_allclose(matrix[torch.arange(real), matrix_columns[:real]].sum(), expected, rtol=1e-5)
        left = sorted(set(range(90)) - set(matrix_columns[:real].tolist()))
        assert matrix_columns[real:].tolist() == left[: num_rows - real]


def test_real_rows_need_no_more_rows_than_columns() -> None:
    with pytest.raises(ValueError, match="rows <= columns"):
        batched_linear_assignment(torch.rand(1, 5, 4), torch.tensor([2]))
