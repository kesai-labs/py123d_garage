# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""
The Triton clip-AdamW update, plain and Nesterov, against a float64 run of native torch over several steps: parameters and both moments may
be at most twice as far from float64 as native torch's float32 result, plus two float32 epsilons.
"""

from __future__ import annotations

import math

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
pytest.importorskip("py123d_garage_extensions")

from py123d_garage_extensions.adamw import clip_adamw_update_triton

from py123d_garage.training.nadamw import clip_adamw_update

_BETA1, _BETA2, _EPS, _WEIGHT_DECAY, _LR = 0.9, 0.999, 1e-8, 0.01, 3e-4


def _error(value: torch.Tensor, reference: torch.Tensor) -> float:
    return float((value.double() - reference).abs().max() / reference.abs().max().clamp_min(1e-30))


@pytest.mark.parametrize("nesterov", [False, True])
@pytest.mark.parametrize("num_elements", [1, 2047, 2048, 100_003])
def test_triton_update_matches_native_over_steps(num_elements: int, nesterov: bool) -> None:
    generator = torch.Generator(device="cuda").manual_seed(0)
    start = torch.randn(num_elements, device="cuda", dtype=torch.float64, generator=generator)
    states = {
        name: [start.to(dtype).clone(), torch.zeros_like(start, dtype=dtype), torch.zeros_like(start, dtype=dtype)]
        for name, dtype in (("kernel", torch.float32), ("native", torch.float32), ("reference", torch.float64))
    }
    for step in range(1, 6):
        gradient = torch.randn(num_elements, device="cuda", dtype=torch.float64, generator=generator)
        scale = torch.tensor(0.7, device="cuda", dtype=torch.float64)
        bias1, bias2 = 1.0 - _BETA1**step, 1.0 - _BETA2**step
        hyperparameters = torch.tensor([_LR, _LR / bias1, math.sqrt(bias2)], device="cuda", dtype=torch.float64)
        for name, function in (
            ("kernel", clip_adamw_update_triton),
            ("native", clip_adamw_update),
            ("reference", clip_adamw_update),
        ):
            params, exp_avg, exp_avg_sq = states[name]
            dtype = params.dtype
            function(
                params,
                gradient.to(dtype),
                exp_avg,
                exp_avg_sq,
                scale.to(dtype),
                hyperparameters.to(dtype),
                _BETA1,
                _BETA2,
                _EPS,
                _WEIGHT_DECAY,
                nesterov=nesterov,
            )
    eps = torch.finfo(torch.float32).eps
    for index, label in enumerate(("params", "exp_avg", "exp_avg_sq")):
        kernel_error = _error(states["kernel"][index], states["reference"][index])
        native_error = _error(states["native"][index], states["reference"][index])
        assert kernel_error <= 2.0 * native_error + 2.0 * eps, (label, kernel_error, native_error)
