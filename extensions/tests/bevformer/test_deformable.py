# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""The Triton deformable sampling against the torch path: outputs, gradients, the query mask, the op and the patch."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest
import torch
from py123d_garage_extensions.bevformer.deformable import (
    _level_table,
    deformable_sampling_triton,
    fused_deformable_sampling,
    register_deformable_sampling_ops,
)
from py123d_garage_extensions.registry import KERNELS, Dispatcher

from py123d_garage.common import runtime_typing
from py123d_garage.policy.bevformer.bev_encoder import (
    MSDeformableAttention3D,
    multi_scale_deformable_attention,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="the deformable sampling runs a Triton kernel")

_SHAPES = [(24, 34), (12, 17), (6, 9), (3, 5), (2, 3)]


def _inputs(
    num_levels: int,
    value_dtype: torch.dtype,
    head_channels: int = 16,
) -> tuple[torch.Tensor, list[tuple[int, int]], torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device="cuda").manual_seed(0)
    shapes = _SHAPES[:num_levels]
    num_values = sum(height * width for height, width in shapes)
    batch, num_queries, num_heads, num_points = 2, 77, 4, 3
    value = torch.randn(batch, num_values, num_heads, head_channels, device="cuda", generator=generator)
    # Some samples fall outside the map, where the padding is zero.
    locations = torch.rand(batch, num_queries, num_heads, num_levels, num_points, 2, device="cuda", generator=generator)
    weights = torch.rand(batch, num_queries, num_heads, num_levels, num_points, device="cuda", generator=generator)
    return (
        value.to(value_dtype).requires_grad_(),
        shapes,
        (locations * 1.4 - 0.2).requires_grad_(),
        weights.softmax(-1).requires_grad_(),
    )


def _assert_grads_close(grads: tuple[torch.Tensor, ...], expected_grads: tuple[torch.Tensor, ...]) -> None:
    for grad, expected_grad in zip(grads, expected_grads, strict=True):
        assert grad.dtype == expected_grad.dtype
        tolerance = 1e-2 if grad.dtype == torch.bfloat16 else 1e-4
        torch.testing.assert_close(
            grad,
            expected_grad,
            rtol=tolerance,
            atol=tolerance * expected_grad.abs().max().item(),
        )


@pytest.mark.parametrize("head_channels", [16, 24])
@pytest.mark.parametrize("num_levels", [1, 2, 5])
@pytest.mark.parametrize("value_dtype", [torch.float32, torch.bfloat16])
def test_kernel_matches_torch(
    num_levels: int,
    value_dtype: torch.dtype,
    head_channels: int,
) -> None:
    value, shapes, locations, weights = _inputs(num_levels, value_dtype, head_channels)
    expected = multi_scale_deformable_attention(value.float(), shapes, locations, weights)
    output = fused_deformable_sampling(value, shapes, locations, weights)
    assert output is not None
    assert output.dtype == torch.float32
    torch.testing.assert_close(output, expected, rtol=1e-5, atol=1e-5)

    grad_output = torch.randn_like(expected)
    expected_grads = torch.autograd.grad(expected, (value, locations, weights), grad_output)
    grads = torch.autograd.grad(output, (value, locations, weights), grad_output)
    _assert_grads_close(grads, expected_grads)


def test_inactive_queries_get_zeros() -> None:
    value, shapes, locations, weights = _inputs(4, torch.float32)
    active = torch.rand(locations.shape[:2], device="cuda", generator=torch.Generator("cuda").manual_seed(1)) < 0.6
    output = fused_deformable_sampling(value, shapes, locations, weights, active)
    assert output is not None
    expected = multi_scale_deformable_attention(value, shapes, locations, weights) * active[..., None]
    torch.testing.assert_close(output, expected, rtol=1e-5, atol=1e-5)

    # Masked like the caller masks the output, the torch path's gradients are the kernels' ones.
    grad_output = torch.randn_like(expected)
    expected_grads = torch.autograd.grad(expected, (value, locations, weights), grad_output)
    grads = torch.autograd.grad(output, (value, locations, weights), grad_output)
    _assert_grads_close(grads, expected_grads)


def test_op_registration() -> None:
    register_deformable_sampling_ops()
    value, shapes, locations, weights = _inputs(2, torch.float32)
    levels = _level_table(shapes, torch.device("cuda"))
    torch.library.opcheck(
        torch.ops.py123d_garage.deformable_sampling.default,
        (value, locations, weights, None, levels),
    )
    active = torch.ones(locations.shape[:2], dtype=torch.bool, device="cuda")
    torch.library.opcheck(
        torch.ops.py123d_garage.deformable_sampling.default,
        (value, locations, weights, active, levels),
    )


def test_the_kernel_matches_the_attention_and_compiles() -> None:
    # Dynamo cannot trace the beartype wrappers of the jaxtyping import hook, so under the hook the test reruns itself
    # in a subprocess with the hook off.
    if runtime_typing.hook_manager is not None:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                f"{__file__}::{test_the_kernel_matches_the_attention_and_compiles.__name__}",
                "-q",
            ],
            check=True,
            env=os.environ | {"PY123D_GARAGE_RUNTIME_TYPE_CHECKING": "false"},
        )
        return
    torch.manual_seed(0)
    attention = MSDeformableAttention3D(
        embed_dims=64,
        num_heads=4,
        num_levels=2,
        num_points=4,
        num_anchors=2,
        points_start_near=True,
    ).cuda()
    query = torch.randn(2, 50, 64, device="cuda")
    value = torch.randn(2, sum(height * width for height, width in _SHAPES[:2]), 64, device="cuda")
    reference_points = torch.rand(2, 50, 2, 2, device="cuda")
    active = torch.rand(2, 50, device="cuda") < 0.7
    expected = attention(query, value, reference_points, _SHAPES[:2])
    triton_kernel = next(entry for entry in KERNELS if entry.implementation is deformable_sampling_triton)
    multi_scale_deformable_attention.replacement = Dispatcher(multi_scale_deformable_attention, [triton_kernel])
    torch.testing.assert_close(attention(query, value, reference_points, _SHAPES[:2]), expected, rtol=1e-5, atol=1e-5)
    compiled = torch.compile(attention, fullgraph=True)
    torch.testing.assert_close(compiled(query, value, reference_points, _SHAPES[:2]), expected, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(
        compiled(query, value, reference_points, _SHAPES[:2], active),
        expected * active[..., None],
        rtol=1e-5,
        atol=1e-5,
    )
