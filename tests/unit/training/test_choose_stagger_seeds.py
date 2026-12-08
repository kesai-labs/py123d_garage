# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI
"""stagger_seeds left to auto: on where the all-reduce is slow next to the step, an explicit value always stays."""

from __future__ import annotations

from py123d_garage.training.gradient_all_reduce import GradientAllReduce, choose_stagger_seeds

_PCIE = GradientAllReduce(symmetric_memory=False, bf16=True)
_NVLINK = GradientAllReduce(symmetric_memory=True, bf16=False)


def test_auto_staggers_several_seeds_on_several_ranks_without_symmetric_memory() -> None:
    assert choose_stagger_seeds(None, _PCIE, world_size=8, num_seeds=3, serial_seeds=False)
    assert not choose_stagger_seeds(None, _NVLINK, world_size=8, num_seeds=3, serial_seeds=False)


def test_auto_leaves_nothing_to_stagger_off() -> None:
    assert not choose_stagger_seeds(None, _PCIE, world_size=1, num_seeds=3, serial_seeds=False)
    assert not choose_stagger_seeds(None, _PCIE, world_size=8, num_seeds=1, serial_seeds=False)
    assert not choose_stagger_seeds(None, _PCIE, world_size=8, num_seeds=3, serial_seeds=True)


def test_an_explicit_value_stays() -> None:
    assert not choose_stagger_seeds(False, _PCIE, world_size=8, num_seeds=3, serial_seeds=False)
    assert choose_stagger_seeds(True, _NVLINK, world_size=8, num_seeds=3, serial_seeds=False)
