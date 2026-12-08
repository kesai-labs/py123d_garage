# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""Labels that travel as uint16 reach the step as int32, with their values."""

from __future__ import annotations

import torch

from py123d_garage.training.lightning_module import widened_transport_tensor


def test_uint16_widens_to_int32_and_keeps_every_code() -> None:
    codes = torch.tensor([0, 1, 40_000, 65_535], dtype=torch.uint16)
    widened = widened_transport_tensor(codes)
    assert widened.dtype == torch.int32
    assert widened.tolist() == [0, 1, 40_000, 65_535]
    # What the per-dataset logging does to every label, and what a uint16 tensor cannot do on CUDA.
    assert widened[torch.tensor([True, False, True, False])].tolist() == [0, 40_000]


def test_other_types_pass_through_untouched() -> None:
    for dtype in (torch.uint8, torch.int32, torch.int64, torch.float32, torch.bool):
        tensor = torch.zeros(3, dtype=dtype)
        assert widened_transport_tensor(tensor) is tensor
