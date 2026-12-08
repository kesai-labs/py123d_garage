# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""The gradient all-reduce in a narrower dtype rounds the averaged gradient once and leaves the fp32 sum exact; with frozen parameters it covers the trainable parts of the buffer alone."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import torch
import torch.distributed as dist

from py123d_garage.api.abstract_policy import AnyPolicy
from py123d_garage.training.concurrent_seeds_training import (
    _all_reduce_mean,  # pyright: ignore[reportPrivateUsage]
    _trainable_gradient_ranges,  # pyright: ignore[reportPrivateUsage]
)
from py123d_garage.training.nadamw import NAdamW


def test_reduce_buffer_rounds_the_average_once(tmp_path: Path) -> None:
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'store'}", rank=0, world_size=1)
    try:
        torch.manual_seed(0)
        flat = torch.randn(1000)
        # One rank stands in for four: the sum is the rank's own share, so only the division and the rounding show.
        reduced = flat.clone()
        _all_reduce_mean(reduced, 4, torch.empty_like(reduced, dtype=torch.bfloat16), None)
        torch.testing.assert_close(reduced, (flat / 4).to(torch.bfloat16).float(), rtol=0, atol=0)
        plain = flat.clone()
        _all_reduce_mean(plain, 4, None, None)
        torch.testing.assert_close(plain, flat / 4, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


def _model() -> torch.nn.Sequential:
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Linear(40, 48), torch.nn.Linear(48, 48), torch.nn.Linear(48, 4))


def test_the_trainable_ranges_leave_out_frozen_parameters_and_merge_neighbours() -> None:
    """Matrices in one group and biases in another: freezing the middle layer splits each group's part in two."""
    model = _model()
    matrices = [layer.weight for layer in model]
    biases = [layer.bias for layer in model]
    optimizer = NAdamW([[{"params": matrices}, {"params": biases}]], lr=1e-3)
    (flat,) = optimizer.flat_gradients
    policy = cast(AnyPolicy, model)
    assert _trainable_gradient_ranges(policy, flat) is None

    model[1].requires_grad_(False)
    ranges = _trainable_gradient_ranges(policy, flat)

    assert ranges is not None
    offsets = {id(parameter): (parameter.grad.storage_offset(), parameter.numel()) for parameter in model.parameters()}  # pyright: ignore[reportOptionalMemberAccess]
    covered = torch.zeros(flat.numel(), dtype=torch.bool)
    for start, end in ranges:
        covered[start:end] = True
    for parameter in model.parameters():
        start, numel = offsets[id(parameter)]
        assert bool(covered[start : start + numel].all()) == parameter.requires_grad
    # The last matrix and the first bias are neighbours in the buffer, so they share a range.
    assert len(ranges) == 3

    model[0].requires_grad_(False)
    model[2].requires_grad_(False)
    assert _trainable_gradient_ranges(policy, flat) == []


def test_ranges_are_averaged_and_the_rest_is_left_alone(tmp_path: Path) -> None:
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'store'}", rank=0, world_size=1)
    try:
        torch.manual_seed(0)
        flat = torch.randn(1000)
        ranges = [(0, 100), (400, 650)]
        for reduce_buffer in (None, torch.empty_like(flat, dtype=torch.bfloat16)):
            reduced = flat.clone()
            _all_reduce_mean(reduced, 4, reduce_buffer, ranges)
            expected = flat.clone()
            for start, end in ranges:
                averaged = flat[start:end] / 4
                expected[start:end] = averaged if reduce_buffer is None else averaged.to(torch.bfloat16).float()
            torch.testing.assert_close(reduced, expected, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()
