# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI
# Ported from kesai-labs/lead-dev, branch dev-v2.0.0, lead/tests/unittests/common/test_linear_assignment.py.

"""
The Triton assignment kernel against scipy: the same total cost at every size up to its largest block, strided and
transposed, inside a recorded CUDA graph and a compiled function; and the check that keeps or drops it in a training.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
import torch
from scipy.optimize import linear_sum_assignment

pytest.importorskip("py123d_garage_extensions")

from py123d_garage_extensions import registry
from py123d_garage_extensions.linear_assignment import (
    MAX_BLOCK,
    _same_assignment,
    _supports,
    linear_assignment_triton,
)
from py123d_garage_extensions.registry import prepare

from py123d_garage.common.linear_assignment import batched_linear_assignment

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _scipy_costs(cost: torch.Tensor) -> npt.NDArray[np.float64]:
    matrices = cost.double().cpu().numpy()
    return np.array([matrix[linear_sum_assignment(matrix)].sum() for matrix in matrices])


def test_the_kernel_declines_the_cpu_and_matrices_past_its_block() -> None:
    assert _supports(torch.rand(1, 4, 4)) == "needs CUDA"
    if torch.cuda.is_available():
        assert _supports(torch.rand(1, 4, MAX_BLOCK - 1).cuda()) is True
        assert _supports(torch.rand(1, 4, MAX_BLOCK).cuda()) == f"more than {MAX_BLOCK - 1} rows or columns"


def test_the_check_accepts_another_optimum_among_ties_and_rejects_a_worse_assignment() -> None:
    generator = torch.Generator().manual_seed(0)
    cost = torch.rand(4, 90, 90, generator=generator)
    cost[:, :, 7:] = 0.0
    rows, columns = batched_linear_assignment(cost)
    assert _same_assignment((rows, columns), (rows, columns), cost) is None
    # The same boxes on the same queries, the queries without a box on other padding slots: as good.
    padded = columns >= 7
    shuffled = columns.clone()
    shuffled[padded] = columns[padded].flip(0)
    assert not torch.equal(shuffled, columns)
    assert _same_assignment((rows, shuffled), (rows, columns), cost) is None
    worse = columns.roll(1, dims=1)
    assert "total cost" in str(_same_assignment((rows, worse), (rows, columns), cost))
    twice = columns.clone()
    twice[:, 0] = twice[:, 1]
    assert "twice" in str(_same_assignment((rows, twice), (rows, columns), cost))


def test_the_registry_keeps_a_kernel_whose_output_differs_only_among_ties(tmp_path: Path) -> None:
    """A stand-in for the Triton kernel on the CPU: scipy on the flipped matrix picks other padding slots."""
    generator = torch.Generator().manual_seed(0)
    cost = torch.rand(2, 90, 90, generator=generator)
    cost[:, :, 7:] = 0.0

    def flipped(matrices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        rows, columns = batched_linear_assignment.native(matrices.flip(2))
        return rows, matrices.shape[2] - 1 - columns

    def wrong(matrices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        rows, columns = batched_linear_assignment.native(matrices)
        return rows, columns.roll(1, dims=1)

    def run_step() -> None:
        batched_linear_assignment(cost)

    saved_kernels = list(registry.KERNELS)
    try:
        for implementation, state in ((flipped, "active"), (wrong, "failed")):
            registry.KERNELS[:] = [
                registry.Kernel(
                    batched_linear_assignment,
                    implementation,
                    lambda *_args, **_kwargs: True,
                    implementation.__name__,
                    False,
                    same_result=_same_assignment,
                ),
            ]
            prepare(run_step, tmp_path)
            assert registry.KERNELS[0].state == state, registry.KERNELS[0].reason
    finally:
        registry.KERNELS[:] = saved_kernels
        batched_linear_assignment.replacement = None


def _check(cost: torch.Tensor) -> None:
    rows, columns = linear_assignment_triton(cost)
    num_pairs = min(cost.shape[1], cost.shape[2])
    assert rows.shape == columns.shape == (cost.shape[0], num_pairs)
    for matrix_rows, matrix_columns in zip(rows.cpu(), columns.cpu(), strict=True):
        assert torch.equal(matrix_rows, torch.sort(matrix_rows).values)
        assert len(set(matrix_rows.tolist())) == num_pairs
        assert len(set(matrix_columns.tolist())) == num_pairs
    batch = torch.arange(cost.shape[0])[:, None]
    totals = cost.double().cpu()[batch, rows.cpu(), columns.cpu()].sum(dim=1).numpy()
    np.testing.assert_allclose(totals, _scipy_costs(cost), rtol=1e-5, atol=1e-4)


# 90 is the box head's max_num_boxes, MAX_BLOCK - 1 the most columns the kernel takes.
@cuda
@pytest.mark.parametrize("size", [1, 2, 7, 20, 31, 63, 64, 90, 127, 128, MAX_BLOCK - 1])
def test_random_square_matches_scipy(size: int) -> None:
    generator = torch.Generator().manual_seed(size)
    _check(torch.rand(32, size, size, generator=generator).cuda())


@cuda
@pytest.mark.parametrize(("num_rows", "num_columns"), [(5, 20), (20, 5), (1, 30), (17, 18), (40, 90), (90, 40)])
def test_rectangular_matches_scipy(num_rows: int, num_columns: int) -> None:
    generator = torch.Generator().manual_seed(num_rows * 100 + num_columns)
    _check(torch.randn(16, num_rows, num_columns, generator=generator).cuda())


@cuda
def test_ties_reach_the_optimal_cost() -> None:
    generator = torch.Generator().manual_seed(0)
    _check(torch.randint(0, 3, (64, 20, 20), generator=generator).float().cuda())


@cuda
def test_constant_and_identity_costs() -> None:
    _check(torch.ones(4, 20, 20).cuda())
    _check((1.0 - torch.eye(20)).expand(4, -1, -1).contiguous().cuda())


@cuda
def test_padding_columns_of_one_cost_pass_the_check_against_scipy() -> None:
    """The DETR decoder's case: 96 matrices (three seeds of 32), 90 queries, a few boxes, the other slots at zero."""
    generator = torch.Generator().manual_seed(0)
    cost = torch.rand(96, 90, 90, generator=generator)
    cost[:, :, 7:] = 0.0
    cost = cost.cuda()
    assert _same_assignment(linear_assignment_triton(cost), batched_linear_assignment.native(cost), cost) is None


@cuda
def test_strided_input() -> None:
    _check(torch.rand(8, 20, 40).cuda()[:, :, ::2])


@cuda
def test_captured_in_a_cuda_graph() -> None:
    cost = torch.rand(16, 90, 90).cuda()
    linear_assignment_triton(cost)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        rows, columns = linear_assignment_triton(cost)
    cost.copy_(torch.rand(16, 90, 90).cuda())
    graph.replay()
    torch.cuda.synchronize()
    batch = torch.arange(16)[:, None]
    totals = cost.double().cpu()[batch, rows.cpu(), columns.cpu()].sum(dim=1).numpy()
    np.testing.assert_allclose(totals, _scipy_costs(cost), rtol=1e-5, atol=1e-4)


@cuda
def test_the_host_path_refuses_a_recorded_graph() -> None:
    cost = torch.rand(2, 8, 8).cuda()
    graph = torch.cuda.CUDAGraph()
    with pytest.raises(RuntimeError, match="py123d_garage_extensions kernel is not active"), torch.cuda.graph(graph):
        batched_linear_assignment.native(cost)


@cuda
def test_compiles_without_graph_break() -> None:
    cost = torch.rand(16, 90, 90).cuda()
    linear_assignment_triton(cost)
    compiled = torch.compile(linear_assignment_triton, fullgraph=True)
    rows, columns = compiled(cost)
    batch = torch.arange(16)[:, None]
    totals = cost.double().cpu()[batch, rows.cpu(), columns.cpu()].sum(dim=1).numpy()
    np.testing.assert_allclose(totals, _scipy_costs(cost), rtol=1e-5, atol=1e-4)


@cuda
@pytest.mark.parametrize("num_rows", [5, 90, MAX_BLOCK - 1])
def test_real_rows_match_the_host_path(num_rows: int) -> None:
    """The DETR decoder's case with slots as rows: the labelled ones solved, the empty ones taking the queries left."""
    generator = torch.Generator().manual_seed(num_rows)
    cost = torch.rand(96, num_rows, MAX_BLOCK - 1 if num_rows == MAX_BLOCK - 1 else 90, generator=generator).cuda()
    num_real_rows = torch.randint(0, num_rows + 1, (96,), generator=generator).cuda()
    num_real_rows[:3] = torch.tensor([0, 1, num_rows])
    result = linear_assignment_triton(cost, num_real_rows)
    native = batched_linear_assignment.native(cost, num_real_rows)
    assert _same_assignment(result, native, cost, num_real_rows) is None
    # The padding rows take the free columns in increasing order on both paths.
    _, columns = result
    _, native_columns = native
    for matrix_columns, native_matrix_columns, real in zip(
        columns.cpu(),
        native_columns.cpu(),
        num_real_rows.tolist(),
        strict=True,
    ):
        if set(matrix_columns[:real].tolist()) == set(native_matrix_columns[:real].tolist()):
            assert torch.equal(matrix_columns[real:], native_matrix_columns[real:])


@cuda
def test_real_rows_in_a_cuda_graph_and_compiled() -> None:
    cost = torch.rand(16, 90, 90).cuda()
    num_real_rows = torch.randint(0, 91, (16,)).cuda()
    native = batched_linear_assignment.native(cost, num_real_rows)
    linear_assignment_triton(cost, num_real_rows)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        recorded = linear_assignment_triton(cost, num_real_rows)
    graph.replay()
    assert _same_assignment(recorded, native, cost, num_real_rows) is None
    compiled = torch.compile(linear_assignment_triton, fullgraph=True)
    assert _same_assignment(compiled(cost, num_real_rows), native, cost, num_real_rows) is None
