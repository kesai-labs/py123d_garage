# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""The planning-grid down-sampling normalizes each cell over its channels, so the batch never enters a cell."""

from __future__ import annotations

import torch
from timm.layers.norm import LayerNorm2d
from torch import nn

from py123d_garage.policy.base_bev.blocks.downsampler import BevDownsampler


def test_two_stages_quarter_the_grid_and_widen_to_the_planning_channels() -> None:
    downsampler = BevDownsampler(32, 64, 2)
    assert downsampler(torch.randn(2, 32, 16, 16)).shape == (2, 64, 4, 4)
    assert any(isinstance(module, LayerNorm2d) for module in downsampler.modules())
    assert not any(isinstance(module, nn.modules.batchnorm._BatchNorm) for module in downsampler.modules())


def test_in_training_a_sample_does_not_depend_on_the_other_samples() -> None:
    """Per-cell statistics: another sample of the batch leaves a sample's output alone, in train mode too."""
    torch.manual_seed(0)
    downsampler = BevDownsampler(32, 32, 1).train()
    cells = torch.randn(2, 32, 16, 16)
    louder = cells.clone()
    louder[1] *= 10.0
    torch.testing.assert_close(downsampler(cells)[0], downsampler(louder)[0])
