# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""Every rank draws its own random numbers, also after Lightning seeded all ranks alike."""

from __future__ import annotations

import lightning as L
import torch
from lightning.fabric.utilities.seed import reset_seed

from py123d_garage.training.lightning_module import seed_rank


def _draws_of_rank(global_rank: int, epoch: int = 0) -> torch.Tensor:
    L.seed_everything(0, workers=True, verbose=False)
    # What Lightning's DDP setup runs on every rank when fitting starts.
    reset_seed()
    seed_rank(global_rank, world_size=8, epoch=epoch)
    return torch.rand(16)


def test_ranks_draw_different_numbers_after_lightnings_reset() -> None:
    draws = [_draws_of_rank(rank) for rank in range(8)]
    for first in range(8):
        for second in range(first + 1, 8):
            assert not torch.equal(draws[first], draws[second])


def test_a_rank_repeats_its_draws_and_a_resume_starts_a_new_stream() -> None:
    assert torch.equal(_draws_of_rank(3), _draws_of_rank(3))
    assert not torch.equal(_draws_of_rank(3, epoch=0), _draws_of_rank(3, epoch=1))
    assert not torch.equal(_draws_of_rank(0, epoch=1), _draws_of_rank(7, epoch=0))
