# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""The deformable sampling statistics at init, where every value is known: no query-dependent offsets, uniform weights."""

from __future__ import annotations

import math

import pytest
import torch

from py123d_garage.policy.bevformer.bev_encoder import MSDeformableAttention3D

HEADS, LEVELS, POINTS, ANCHORS, DIMS = 8, 2, 8, 4, 32
SHAPES = [(8, 12), (4, 6)]


@pytest.mark.parametrize("points_start_near", [False, True])
def test_statistics_at_init(points_start_near: bool) -> None:
    torch.manual_seed(0)
    attention = MSDeformableAttention3D(DIMS, HEADS, LEVELS, POINTS, ANCHORS, points_start_near)
    attention.sampling_statistics = []
    batch, queries = 2, 5
    query = torch.randn(batch, queries, DIMS)
    value = torch.randn(batch, sum(height * width for height, width in SHAPES), DIMS)
    # Reference points in the image's middle, so no sample leaves it.
    reference_points = torch.full((batch, queries, ANCHORS, 2), 0.5)
    attention(query, value, reference_points, SHAPES)

    weight, pairs, _, samples, _, reach, content, entropy, top = attention.sampling_statistics[0].unbind(0)
    ray_lengths = attention.sampling_offsets.bias.view(HEADS, LEVELS, -1, 2).norm(dim=-1)
    # Uniform weights: the weighted reach is the mean ray length of each level.
    torch.testing.assert_close(reach / weight, ray_lengths.mean((0, 2)))
    # The weight is zero-initialized, so the offsets are the bias alone.
    torch.testing.assert_close(content / samples, torch.zeros(LEVELS))
    num_samples = LEVELS * POINTS
    torch.testing.assert_close(entropy.sum() / pairs[0], torch.tensor(math.log(num_samples)))
    torch.testing.assert_close(top.sum() / pairs[0], torch.tensor(1.0 / num_samples))
