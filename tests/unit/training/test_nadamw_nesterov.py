# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""NAdamW's nesterov against NAdamW as AlgoPerf's baseline writes it, after clip_grad_norm_, on the CPU and the GPU."""

from __future__ import annotations

import copy
import math

import pytest
import torch
from torch import nn

from py123d_garage.training.nadamw import NAdamW

_DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]
_LR = 1e-3
_WEIGHT_DECAY = 0.01
_MAX_NORM = 1.0
_BETA1, _BETA2, _EPS = 0.9, 0.999, 1e-8


def _model(seed: int, device: str) -> nn.Module:
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(6, 12), nn.LayerNorm(12), nn.Linear(12, 3)).to(device)


def _groups(model: nn.Module) -> list[dict[str, object]]:
    return [
        {
            "params": [parameter for parameter in model.parameters() if parameter.ndim >= 2],
            "weight_decay": _WEIGHT_DECAY,
        },
        {"params": [parameter for parameter in model.parameters() if parameter.ndim < 2], "weight_decay": 0.0},
    ]


@torch.no_grad()
def _reference_nadamw_step(
    model: nn.Module,
    state: dict[nn.Parameter, list[torch.Tensor]],
    step: int,
    lr: float,
) -> None:
    """AlgoPerf's PyTorch NAdamW: decoupled decay, both moments, then the update along the look-ahead moment."""
    for group in _groups(model):
        for parameter in group["params"]:  # pyright: ignore[reportGeneralTypeIssues]
            assert isinstance(parameter, nn.Parameter)
            assert parameter.grad is not None
            exp_avg, exp_avg_sq = state.setdefault(
                parameter,
                [torch.zeros_like(parameter), torch.zeros_like(parameter)],
            )
            gradient = parameter.grad
            parameter.mul_(1.0 - lr * float(group["weight_decay"]))  # pyright: ignore[reportArgumentType]
            exp_avg.lerp_(gradient, 1.0 - _BETA1)
            exp_avg_sq.mul_(_BETA2).addcmul_(gradient, gradient, value=1.0 - _BETA2)
            look_ahead = gradient.lerp(exp_avg, _BETA1)
            denominator = (exp_avg_sq.sqrt() / math.sqrt(1.0 - _BETA2**step)).add_(_EPS)
            parameter.addcdiv_(look_ahead, denominator, value=-lr / (1.0 - _BETA1**step))


@pytest.mark.parametrize("device", _DEVICES)
def test_nesterov_matches_algoperf_nadamw_with_clipping(device: str) -> None:
    """Clipped and unclipped steps, a learning-rate change half way, two models with their own clipping norms."""
    models = [_model(0, device), _model(1, device)]
    references = copy.deepcopy(models)
    optimizer = NAdamW(
        [_groups(model) for model in models],
        lr=_LR,
        betas=(_BETA1, _BETA2),
        eps=_EPS,
        max_grad_norm=_MAX_NORM,
        nesterov=True,
    )
    states: list[dict[nn.Parameter, list[torch.Tensor]]] = [{} for _ in references]
    lr = _LR
    for step, scale in enumerate((1.0, 1e-3, 1.0, 10.0, 1e-3), start=1):
        if step == 3:
            lr = _LR / 2
            for group in optimizer.param_groups:
                group["lr"] = lr
        torch.manual_seed(step)
        for model, reference in zip(models, references, strict=True):
            for parameter, reference_parameter in zip(model.parameters(), reference.parameters(), strict=True):
                gradient = torch.randn_like(parameter) * scale
                assert parameter.grad is not None
                parameter.grad.copy_(gradient)
                reference_parameter.grad = gradient.clone()
        for reference, state in zip(references, states, strict=True):
            torch.nn.utils.clip_grad_norm_(reference.parameters(), _MAX_NORM)
            _reference_nadamw_step(reference, state, step, lr)
        optimizer.step()
        optimizer.zero_grad()
    for model, reference in zip(models, references, strict=True):
        for parameter, reference_parameter in zip(model.parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(parameter, reference_parameter, atol=1e-6, rtol=1e-5)
