# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""
A seed that skips every step of a log interval stops the training after its weights are written out; occasional
skips do not.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from py123d_garage.training.lightning_module import PolicyLightningModule


def _module() -> Any:
    module = SimpleNamespace(_seeds=[0, 1, 2], global_step=0, _skips_at_last_log=None, dumped=[])
    module._dump_stuck_seeds = module.dumped.append
    return module


def _check(module: Any, global_step: int, skipped: list[float]) -> None:
    module.global_step = global_step
    PolicyLightningModule._stop_on_stuck_seed(module, torch.tensor(skipped))  # pyright: ignore[reportPrivateUsage]


def test_occasional_skips_go_on() -> None:
    module = _module()
    _check(module, 1000, [0.0, 0.0, 0.0])
    _check(module, 2000, [3.0, 0.0, 999.0])
    _check(module, 3000, [3.0, 1.0, 1500.0])
    assert module.dumped == []


def test_a_seed_skipping_every_step_stops_the_training() -> None:
    module = _module()
    _check(module, 1000, [0.0, 811.0, 0.0])
    with pytest.raises(RuntimeError, match=r"seeds \[1\] skipped all 1000 steps since step 1000"):
        _check(module, 2000, [0.0, 1811.0, 0.0])
    # The stuck seed's weights and the batch are written out before the training stops.
    assert module.dumped == [[1]]
