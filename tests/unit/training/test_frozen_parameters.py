# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""Parameters frozen during a training: NAdamW and Muon leave them as they are and update the rest as before."""

from __future__ import annotations

import copy

import pytest
import torch
from torch import Tensor, nn

from py123d_garage.training.muon import Muon
from py123d_garage.training.nadamw import NAdamW

_LR = 1e-2
_WEIGHT_DECAY = 0.1
_MAX_NORM = 1.0


class _Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Linear(40, 48)
        self.neck = nn.Linear(48, 48)
        self.head = nn.Linear(48, 40)


def _model(seed: int) -> _Model:
    torch.manual_seed(seed)
    return _Model()


def _groups(model: _Model, use_muon: bool = False, start_decay: float = 0.0) -> list[dict[str, object]]:
    """The matrices decayed in one group and the biases in another, so a frozen layer splits both."""
    return [
        {
            "params": [model.encoder.weight, model.neck.weight, model.head.weight],
            # A group decays toward zero or toward its start values, not both.
            "weight_decay": 0.0 if start_decay else _WEIGHT_DECAY,
            "start_decay": start_decay,
            **({"use_muon": True} if use_muon else {}),
        },
        {"params": [model.encoder.bias, model.neck.bias, model.head.bias], "weight_decay": 0.0},
    ]


def _set_gradients(model: _Model, seed: int) -> None:
    """Random gradients into the views of the trainable parameters, zeros into the frozen ones'."""
    torch.manual_seed(seed)
    for parameter in model.parameters():
        gradient = torch.randn_like(parameter)
        assert parameter.grad is not None
        parameter.grad.copy_(gradient if parameter.requires_grad else torch.zeros_like(gradient))


def _snapshot(model: _Model) -> dict[str, Tensor]:
    return {name: parameter.detach().clone() for name, parameter in model.named_parameters()}


def _plain_adamw(model: _Model) -> NAdamW:
    return NAdamW([_groups(model)], lr=_LR, max_grad_norm=_MAX_NORM, nesterov=False)


def test_nadamw_leaves_frozen_parameters_and_updates_the_rest_like_torch_adamw() -> None:
    """The middle layer freezes after two steps: no step and no decay for it, torch's AdamW steps for the others."""
    model = _model(0)
    reference = copy.deepcopy(model)
    optimizer = _plain_adamw(model)
    reference_optimizer = torch.optim.AdamW(
        [
            {"params": [reference.encoder.weight, reference.neck.weight, reference.head.weight]},
            {"params": [reference.encoder.bias, reference.neck.bias, reference.head.bias], "weight_decay": 0.0},
        ],
        lr=_LR,
        weight_decay=_WEIGHT_DECAY,
    )
    frozen: dict[str, Tensor] = {}
    for step in range(5):
        if step == 2:
            for frozen_model in (model, reference):
                frozen_model.neck.requires_grad_(False)
            optimizer.select_trainable_parameters()
            frozen = _snapshot(model)
        _set_gradients(model, step)
        for parameter, reference_parameter in zip(model.parameters(), reference.parameters(), strict=True):
            assert parameter.grad is not None
            # torch's AdamW skips a parameter without a gradient: no step and no decay.
            reference_parameter.grad = parameter.grad.clone() if parameter.requires_grad else None
        torch.nn.utils.clip_grad_norm_([p for p in reference.parameters() if p.grad is not None], _MAX_NORM)
        optimizer.step()
        reference_optimizer.step()
    for name in ("neck.weight", "neck.bias"):
        assert torch.equal(model.get_parameter(name), frozen[name]), name
    for parameter, reference_parameter in zip(model.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(parameter, reference_parameter, atol=1e-6, rtol=1e-5)


def test_nadamw_updates_an_unfrozen_parameter_again() -> None:
    model = _model(0)
    optimizer = _plain_adamw(model)
    model.encoder.requires_grad_(False)
    optimizer.select_trainable_parameters()
    before = _snapshot(model)
    _set_gradients(model, 0)
    optimizer.step()
    assert torch.equal(model.encoder.weight, before["encoder.weight"])
    assert not torch.equal(model.head.weight, before["head.weight"])

    model.encoder.requires_grad_(True)
    optimizer.select_trainable_parameters()
    _set_gradients(model, 1)
    optimizer.step()
    assert not torch.equal(model.encoder.weight, before["encoder.weight"])
    assert not torch.equal(model.encoder.bias, before["encoder.bias"])


def test_the_pull_toward_the_start_spares_frozen_parameters() -> None:
    """A group pulled toward its start values: its frozen matrix stays where it moved to, the others are pulled back."""
    model = _model(0)
    start = _snapshot(model)
    optimizer = NAdamW([_groups(model, start_decay=5.0)], lr=_LR)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(0.5)
    model.neck.requires_grad_(False)
    optimizer.select_trainable_parameters()
    for parameter in model.parameters():
        assert parameter.grad is not None
        parameter.grad.zero_()
    optimizer.step()
    torch.testing.assert_close(model.neck.weight, start["neck.weight"] + 0.5, atol=0.0, rtol=0.0)
    for name in ("encoder.weight", "head.weight"):
        torch.testing.assert_close(
            model.get_parameter(name),
            start[name] + 0.5 * (1.0 - _LR * 5.0),
            atol=1e-6,
            rtol=1e-5,
        )


@pytest.mark.parametrize("frozen_layers", [["neck"], ["encoder", "neck", "head"]])
def test_muon_leaves_frozen_matrices_and_updates_the_rest_as_before(frozen_layers: list[str]) -> None:
    """Against a Muon that froze nothing but got zero gradients for the same layers: the other layers move alike."""
    model = _model(0)
    reference = copy.deepcopy(model)
    optimizer = Muon([_groups(model, use_muon=True)], lr=_LR, max_grad_norm=_MAX_NORM)
    reference_optimizer = Muon([_groups(reference, use_muon=True)], lr=_LR, max_grad_norm=_MAX_NORM)
    for step in range(2):
        _set_gradients(model, step)
        _set_gradients(reference, step)
        optimizer.step()
        reference_optimizer.step()
    for layer in frozen_layers:
        model.get_submodule(layer).requires_grad_(False)
    optimizer.select_trainable_parameters()
    frozen = _snapshot(model)
    for step in range(2, 5):
        _set_gradients(model, step)
        for parameter, reference_parameter in zip(model.parameters(), reference.parameters(), strict=True):
            assert parameter.grad is not None
            assert reference_parameter.grad is not None
            reference_parameter.grad.copy_(parameter.grad)
        optimizer.step()
        reference_optimizer.step()
    for name, parameter in model.named_parameters():
        if name.split(".")[0] in frozen_layers:
            assert torch.equal(parameter, frozen[name]), name
        else:
            torch.testing.assert_close(parameter, reference.get_parameter(name), atol=1e-6, rtol=1e-5)
    # The reference still stepped its matrices along their momentum and decayed them.
    assert not torch.equal(reference.neck.weight, frozen["neck.weight"])


@pytest.mark.parametrize("optimizer_class", [NAdamW, Muon])
def test_the_averages_follow_the_trainable_parameters_and_settle_on_the_frozen_ones(
    optimizer_class: type[NAdamW],
) -> None:
    """An average is the mean of a parameter's path: a frozen parameter's stays put, so its average closes in on it."""
    decay = 0.5
    model = _model(0)
    optimizer = optimizer_class([_groups(model, use_muon=optimizer_class is Muon)], lr=_LR, ema_decays=[decay])
    for step in range(2):
        _set_gradients(model, step)
        optimizer.step()
    model.neck.requires_grad_(False)
    optimizer.select_trainable_parameters()
    frozen_weight = model.neck.weight.detach().clone()
    gap = (optimizer.averaged_parameter(model.neck.weight) - frozen_weight).abs().max()
    assert gap > 0
    for step in range(2, 4):
        averages = {name: optimizer.averaged_parameter(p).clone() for name, p in model.named_parameters()}
        _set_gradients(model, step)
        optimizer.step()
        for name, parameter in model.named_parameters():
            torch.testing.assert_close(
                optimizer.averaged_parameter(parameter),
                decay * averages[name] + (1.0 - decay) * parameter,
                atol=1e-7,
                rtol=1e-6,
            )
    assert torch.equal(model.neck.weight, frozen_weight)
    new_gap = (optimizer.averaged_parameter(model.neck.weight) - frozen_weight).abs().max()
    torch.testing.assert_close(new_gap, gap * decay**2, atol=1e-7, rtol=1e-5)


@pytest.mark.parametrize("optimizer_class", [NAdamW, Muon])
def test_a_resumed_optimizer_continues_with_the_frozen_parameters(optimizer_class: type[NAdamW]) -> None:
    """The state dict keeps its layout with frozen parameters: a rebuilt optimizer loads it and steps alike."""
    use_muon = optimizer_class is Muon
    model = _model(0)
    optimizer = optimizer_class([_groups(model, use_muon)], lr=_LR, max_grad_norm=_MAX_NORM, ema_decays=[0.9])
    for step in range(2):
        _set_gradients(model, step)
        optimizer.step()
    model.neck.requires_grad_(False)
    optimizer.select_trainable_parameters()
    _set_gradients(model, 2)
    optimizer.step()

    # The model is rebuilt trainable, the optimizer over every parameter; then the model freezes as before.
    resumed_model = copy.deepcopy(model)
    resumed_model.neck.requires_grad_(True)
    resumed = optimizer_class([_groups(resumed_model, use_muon)], lr=_LR, max_grad_norm=_MAX_NORM, ema_decays=[0.9])
    resumed.load_state_dict(copy.deepcopy(optimizer.state_dict()))
    resumed_model.neck.requires_grad_(False)
    resumed.select_trainable_parameters()
    for step in range(3, 5):
        _set_gradients(model, step)
        _set_gradients(resumed_model, step)
        optimizer.step()
        resumed.step()
    for parameter, resumed_parameter in zip(model.parameters(), resumed_model.parameters(), strict=True):
        torch.testing.assert_close(resumed_parameter, parameter, atol=0.0, rtol=0.0)
        torch.testing.assert_close(
            resumed.averaged_parameter(resumed_parameter),
            optimizer.averaged_parameter(parameter),
            atol=0.0,
            rtol=0.0,
        )


def test_muon_steps_the_adamw_group_behind_a_frozen_parameter_like_torch_adamw() -> None:
    """
    The AdamW group behind the Muon group, whose second moment sits at its own offset in a buffer the Muon group has
    no part of; its first parameter freezes, so its trainable range starts inside the group and must read its own
    second moment, not the frozen parameter's.
    """
    model = _model(0)
    reference = copy.deepcopy(model)
    optimizer = Muon([_groups(model, use_muon=True)], lr=_LR, adamw_nesterov=False)
    reference_biases = [reference.encoder.bias, reference.neck.bias, reference.head.bias]
    reference_optimizer = torch.optim.AdamW([{"params": reference_biases, "weight_decay": 0.0}], lr=_LR)
    for step in range(5):
        if step == 2:
            model.encoder.requires_grad_(False)
            reference.encoder.requires_grad_(False)
            optimizer.select_trainable_parameters()
        _set_gradients(model, step)
        for bias, reference_bias in zip(
            (model.encoder.bias, model.neck.bias, model.head.bias),
            reference_biases,
            strict=True,
        ):
            assert bias.grad is not None
            reference_bias.grad = bias.grad.clone() if bias.requires_grad else None
        optimizer.step()
        reference_optimizer.step()
    for name in ("encoder.bias", "neck.bias", "head.bias"):
        torch.testing.assert_close(model.get_parameter(name), reference.get_parameter(name), atol=1e-6, rtol=1e-5)
