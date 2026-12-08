# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""samples_per_epoch scales every source's weight alike, so the epoch has that many samples in the sources' ratio."""

from __future__ import annotations

from collections import Counter

import lightning as L
import pytest

from py123d_garage.training.train import _MixtureSampler  # pyright: ignore[reportPrivateUsage]


def _draws_per_source(samples_per_epoch: int | None) -> tuple[int, Counter[int]]:
    sampler = _MixtureSampler([100, 10], [1.0, 1.0], 0, 1, samples_per_epoch)
    sampler.trainer = L.Trainer(accelerator="cpu", devices=1, logger=False, enable_progress_bar=False)
    indices = list(sampler)
    return len(sampler), Counter(0 if index < 100 else 1 for index in indices)


@pytest.mark.parametrize(
    ("samples_per_epoch", "expected"),
    [(None, (110, 100, 10)), (220, (220, 200, 20)), (55, (55, 50, 5)), (165, (165, 150, 15))],
)
def test_samples_per_epoch_scales_every_source_alike(
    samples_per_epoch: int | None,
    expected: tuple[int, int, int],
) -> None:
    length, draws = _draws_per_source(samples_per_epoch)
    assert (length, draws[0], draws[1]) == expected


def test_a_partial_pass_draws_distinct_samples() -> None:
    sampler = _MixtureSampler([100], [1.0], 0, 1, 50)
    sampler.trainer = L.Trainer(accelerator="cpu", devices=1, logger=False, enable_progress_bar=False)
    assert len(set(sampler)) == 50
