# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""The weight decay toward the start values in NAdamW and Muon: the pull, a skipped step, resync and a checkpoint."""

from __future__ import annotations

import io

import pytest
import torch
from torch import nn

from py123d_garage.training.muon import Muon
from py123d_garage.training.nadamw import NAdamW
from tests.cuda_warm_up import warm_up_cublas

_LR = 1e-2
_START_DECAY = 5.0


class _Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.first = nn.Linear(40, 48)
        self.last = nn.Linear(48, 4)


def _model(seed: int) -> _Model:
    torch.manual_seed(seed)
    return _Model()


def _groups(model: _Model, use_muon: bool = False) -> list[dict[str, object]]:
    """The first layer pulled toward its start, the last with the usual decay toward zero."""
    return [
        {
            "params": [model.first.weight],
            "weight_decay": 0.0,
            "start_decay": _START_DECAY,
            **({"use_muon": True} if use_muon else {}),
        },
        {"params": [model.first.bias], "weight_decay": 0.0, "start_decay": _START_DECAY},
        {"params": list(model.last.parameters()), "weight_decay": 0.1},
    ]


def _move(model: _Model, offset: float) -> None:
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(offset)


@pytest.mark.parametrize("use_muon", [False, True])
def test_a_zero_gradient_step_pulls_the_group_back_by_its_share_of_the_distance(use_muon: bool) -> None:
    model = _model(0)
    optimizer_class = Muon if use_muon else NAdamW
    optimizer = optimizer_class([_groups(model, use_muon)], lr=_LR)
    start = [parameter.detach().clone() for parameter in model.first.parameters()]
    _move(model, 0.5)
    last_layer = [parameter.detach().clone() for parameter in model.last.parameters()]
    optimizer.step()
    for parameter, start_value in zip(model.first.parameters(), start, strict=True):
        torch.testing.assert_close(parameter, start_value + 0.5 * (1.0 - _LR * _START_DECAY), atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(model.last.weight, last_layer[0] * (1.0 - _LR * 0.1), atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(model.last.bias, last_layer[1] * (1.0 - _LR * 0.1), atol=1e-6, rtol=1e-5)


def test_a_skipped_step_does_not_pull() -> None:
    model = _model(0)
    optimizer = NAdamW([_groups(model)], lr=_LR, max_grad_norm=1.0)
    _move(model, 0.5)
    moved = model.first.weight.detach().clone()
    assert model.first.weight.grad is not None
    model.first.weight.grad.fill_(float("nan"))
    optimizer.step()
    assert torch.equal(model.first.weight, moved)
    assert float(optimizer.skipped_steps[0]) == 1.0


def test_resync_moves_the_start_of_the_given_parameters_only() -> None:
    model = _model(0)
    optimizer = NAdamW([_groups(model)], lr=_LR)
    bias_start = model.first.bias.detach().clone()
    _move(model, 0.5)
    optimizer.resync_starts([model.first.weight, model.last.weight])
    moved_weight = model.first.weight.detach().clone()
    optimizer.step()
    assert torch.equal(model.first.weight, moved_weight)
    torch.testing.assert_close(model.first.bias, bias_start + 0.5 * (1.0 - _LR * _START_DECAY), atol=1e-6, rtol=1e-5)


def test_the_start_values_survive_a_checkpoint() -> None:
    """A resumed optimizer is built on the moved parameters and still pulls toward the first start."""
    model = _model(0)
    optimizer = NAdamW([_groups(model)], lr=_LR)
    start = model.first.weight.detach().clone()
    _move(model, 0.5)
    buffer = io.BytesIO()
    torch.save(optimizer.state_dict(), buffer)
    buffer.seek(0)

    resumed_model = _model(0)
    _move(resumed_model, 0.5)
    resumed = NAdamW([_groups(resumed_model)], lr=_LR)
    resumed.load_state_dict(torch.load(buffer, weights_only=True))
    resumed.step()
    torch.testing.assert_close(
        resumed_model.first.weight,
        start + 0.5 * (1.0 - _LR * _START_DECAY),
        atol=1e-6,
        rtol=1e-5,
    )


def test_a_checkpoint_without_start_values_keeps_the_loaded_parameters_as_the_start() -> None:
    model = _model(0)
    plain = NAdamW([[{"params": list(model.parameters()), "weight_decay": 0.0}]], lr=_LR)
    state = plain.state_dict()
    del state["state"]["starts"]
    resumed_model = _model(0)
    resumed = NAdamW([_groups(resumed_model)], lr=_LR)
    state["param_groups"] = resumed.state_dict()["param_groups"]
    resumed.load_state_dict(state)
    before = resumed_model.first.weight.detach().clone()
    resumed.step()
    assert torch.equal(resumed_model.first.weight, before)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need the GPU")
def test_a_recorded_pull_follows_the_current_learning_rate() -> None:
    """The pull recorded into a CUDA graph replays with the rate load_hyperparameters wrote."""
    model = _model(0).cuda()
    optimizer = NAdamW([_groups(model)], lr=_LR)
    start = model.first.weight.detach().clone()
    _move(model, 0.5)
    (update,) = optimizer.graph_updates()
    graph = torch.cuda.CUDAGraph()
    side_stream = torch.cuda.Stream()
    side_stream.wait_stream(torch.cuda.current_stream())
    warm_up_cublas(side_stream)
    with torch.cuda.graph(graph, stream=side_stream):
        update()
    torch.cuda.current_stream().wait_stream(side_stream)
    distance = 0.5
    for learning_rate in (_LR, _LR / 2):
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        optimizer.load_hyperparameters()
        graph.replay()
        optimizer.step()
        distance *= 1.0 - learning_rate * _START_DECAY
    torch.cuda.synchronize()
    torch.testing.assert_close(model.first.weight, start + distance, atol=1e-6, rtol=1e-5)
