# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI
"""embedding_statistics: the share of the start left in an embedding and its structure, on made-up embeddings."""

from __future__ import annotations

import pytest
import torch

from py123d_garage.policy.base_bev.training_callbacks import embedding_statistics


def test_an_unchanged_random_embedding_is_its_start_without_structure() -> None:
    torch.manual_seed(0)
    start = torch.randn(64, 32)
    statistics = embedding_statistics(start, start, (8, 8))
    assert statistics["cosine_to_start"] == pytest.approx(1.0, abs=1e-5)
    assert abs(statistics["mean_pair_cosine"]) < 0.05
    assert abs(statistics["neighbour_cosine"]) < 0.1
    assert statistics["effective_rank"] > 16


def test_a_learned_smooth_embedding_has_left_its_start() -> None:
    torch.manual_seed(0)
    start = 0.02 * torch.randn(64, 32)
    rows, columns = torch.meshgrid(torch.linspace(-1, 1, 8), torch.linspace(-1, 1, 8), indexing="ij")
    smooth = torch.stack([rows.flatten(), columns.flatten()], -1) @ torch.randn(2, 32)
    statistics = embedding_statistics(start + smooth, start, (8, 8))
    assert statistics["cosine_to_start"] < 0.1
    assert statistics["neighbour_cosine"] > statistics["mean_pair_cosine"] + 0.3
    assert statistics["effective_rank"] < 3


def test_tokens_without_a_grid_have_no_neighbours() -> None:
    frames = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    statistics = embedding_statistics(frames, frames, None)
    assert "neighbour_cosine" not in statistics
    assert statistics["mean_pair_cosine"] == pytest.approx(1.0, abs=1e-5)
    assert statistics["effective_rank"] == pytest.approx(1.0, abs=1e-4)
