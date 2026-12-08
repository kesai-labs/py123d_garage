# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""The recorded step with the seeds in series and with micro-batches takes the steps the concurrent whole-batch one does."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import pytest
import torch
from torch import Tensor, nn
from typing_extensions import override

from py123d_garage.api.abstract_policy import AbstractPolicy, AnyPolicy
from py123d_garage.api.abstract_policy_tensors import (
    AbstractFeatures,
    AbstractLabels,
    AbstractPredictions,
    NavigationConditioning,
)
from py123d_garage.training.concurrent_seeds_training import (
    CapturedSeedsStep,
    SeedInputs,
    _concatenated,  # pyright: ignore[reportPrivateUsage]
    _copy_gradients,  # pyright: ignore[reportPrivateUsage]
    split_micro_batches,
)
from py123d_garage.training.nadamw import NAdamW

_BATCH_SIZE = 8
_SEEDS = 3
_STEPS = 3


@dataclass(frozen=True)
class _Features(AbstractFeatures):
    image: Tensor


@dataclass(frozen=True)
class _Labels(AbstractLabels):
    trajectory: Tensor


@dataclass(frozen=True)
class _Predictions(AbstractPredictions):
    trajectory: Tensor

    @property
    @override
    def ego_trajectory_xy(self) -> Tensor:
        return self.trajectory[..., :2]

    @property
    @override
    def ego_trajectory_se2(self) -> Tensor:
        return self.trajectory


class _Policy(nn.Module):
    """A policy without batch statistics or dropout, so micro-batches give the whole batch's gradient."""

    def __init__(self, seed: int) -> None:
        super().__init__()  # pyright: ignore[reportUnknownMemberType]
        torch.manual_seed(seed)
        self.encoder = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.GELU(), nn.Flatten(), nn.Linear(8 * 6 * 6, 32))
        self.head = nn.Sequential(nn.LayerNorm(32), nn.Linear(32, 4 * 3))

    @override
    def forward(self, features: _Features, navigation: NavigationConditioning) -> _Predictions:
        encoded = self.encoder(features.image) + navigation.target_points.sum(dim=(1, 2), keepdim=False)[:, None]
        return _Predictions(trajectory=self.head(encoded).reshape(-1, 4, 3))

    def compute_loss(self, labels: _Labels, predictions: _Predictions) -> dict[str, Tensor]:
        error = predictions.trajectory - labels.trajectory
        return {"l2": error.square().mean(), "l1": error.abs().mean()}


AbstractPolicy.register(_Policy)


def _inputs(step: int, device: str) -> list[SeedInputs]:
    torch.manual_seed(100 + step)
    return [
        (
            _Features(image=torch.randn(_BATCH_SIZE, 3, 6, 6, device=device)),
            _Labels(trajectory=torch.randn(_BATCH_SIZE, 4, 3, device=device)),
            NavigationConditioning(
                target_points=torch.randn(_BATCH_SIZE, 1, 2, device=device),
                target_point_headings=torch.randn(_BATCH_SIZE, 1, device=device),
            ),
        )
        for _ in range(_SEEDS)
    ]


def _train(
    serial_seeds: bool,
    micro_batches: int,
    copy_gradients: bool,
) -> tuple[list[nn.Module], list[Tensor], Tensor]:
    """Take a few recorded steps; returns the policies, the last step's losses and its first seed's predictions."""
    policies: list[nn.Module] = [_Policy(seed).cuda() for seed in range(_SEEDS)]
    optimizer = NAdamW(
        [[{"params": list(policy.parameters()), "weight_decay": 0.01}] for policy in policies],
        lr=1e-2,
        max_grad_norm=1.0,
    )
    loss_weights = {"l2": torch.tensor(1.0, device="cuda"), "l1": torch.tensor(0.5, device="cuda")}
    step = CapturedSeedsStep(
        cast(list[AnyPolicy], policies),
        loss_weights,
        channels_last=False,
        flat_grads=optimizer.flat_gradients,
        seed_updates=optimizer.graph_updates(),
        copy_gradients=copy_gradients,
        skip_gradient_zeroing=copy_gradients,
        serial_seeds=serial_seeds,
        micro_batches=micro_batches,
    )
    step.capture(_inputs(0, "cuda"))
    for index in range(_STEPS):
        optimizer.load_hyperparameters()
        for seed_index, (features, labels, navigation) in enumerate(_inputs(index, "cuda")):
            step.copy_inputs(seed_index, features, labels, navigation)
        step.replay()
        optimizer.step()
    torch.cuda.synchronize()
    predictions = cast(_Predictions, step.predictions[0])
    return policies, [total.clone() for total in step.totals], predictions.trajectory.clone()


def _assert_same_training(
    first: tuple[list[nn.Module], list[Tensor], Tensor],
    second: tuple[list[nn.Module], list[Tensor], Tensor],
    rtol: float,
    atol: float,
) -> None:
    for policy, other in zip(first[0], second[0], strict=True):
        for (name, parameter), other_parameter in zip(policy.named_parameters(), other.parameters(), strict=True):
            torch.testing.assert_close(
                parameter,
                other_parameter,
                rtol=rtol,
                atol=atol,
                msg=lambda m, name=name: f"{name}: {m}",
            )
    for total, other_total in zip(first[1], second[1], strict=True):
        torch.testing.assert_close(total, other_total, rtol=rtol, atol=atol)
    torch.testing.assert_close(first[2], second[2], rtol=rtol, atol=atol)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need the GPU")
@pytest.mark.parametrize("copy_gradients", [False, True])
def test_seeds_in_series_train_as_the_concurrent_seeds_do(copy_gradients: bool) -> None:
    """Disjoint parameters and the same kernels per seed: the order of the seeds changes nothing."""
    _assert_same_training(
        _train(serial_seeds=False, micro_batches=1, copy_gradients=copy_gradients),
        _train(serial_seeds=True, micro_batches=1, copy_gradients=copy_gradients),
        rtol=0.0,
        atol=0.0,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need the GPU")
@pytest.mark.parametrize("serial_seeds", [False, True])
@pytest.mark.parametrize("copy_gradients", [False, True])
@pytest.mark.parametrize("micro_batches", [2, 4])
def test_micro_batches_train_as_the_whole_batch_does(
    serial_seeds: bool,
    copy_gradients: bool,
    micro_batches: int,
) -> None:
    """The mean of the micro-batches' gradients is the batch's, up to the rounding of the sums."""
    _assert_same_training(
        _train(serial_seeds=False, micro_batches=1, copy_gradients=copy_gradients),
        _train(serial_seeds=serial_seeds, micro_batches=micro_batches, copy_gradients=copy_gradients),
        rtol=1e-4,
        atol=1e-5,
    )


def test_micro_batches_are_row_ordered_views_and_join_back() -> None:
    inputs = _inputs(0, "cpu")[0]
    micro_inputs = split_micro_batches(inputs, 4)
    assert len(micro_inputs) == 4
    assert split_micro_batches(inputs, 1)[0] is inputs
    for micro_index, (features, labels, navigation) in enumerate(micro_inputs):
        rows = slice(2 * micro_index, 2 * micro_index + 2)
        for micro_bundle, bundle in zip((features, labels, navigation), inputs, strict=True):
            for (name, micro_tensor), (_, tensor) in zip(
                micro_bundle.named_tensors(),
                bundle.named_tensors(),
                strict=True,
            ):
                assert micro_tensor.untyped_storage().data_ptr() == tensor.untyped_storage().data_ptr(), name
                torch.testing.assert_close(micro_tensor, tensor[rows], rtol=0, atol=0)
    labels = cast(_Labels, inputs[1])
    joined = _concatenated(
        [_Predictions(trajectory=cast(_Labels, micro_labels).trajectory) for _, micro_labels, _ in micro_inputs],
    )
    torch.testing.assert_close(cast(_Predictions, joined).trajectory, labels.trajectory, rtol=0, atol=0)
    with pytest.raises(AssertionError, match="does not split"):
        split_micro_batches(inputs, 3)


def test_accumulated_gradient_copies_sum_in_the_views() -> None:
    torch.manual_seed(0)
    parameters = [torch.nn.Parameter(torch.randn(shape)) for shape in ((3, 4), (5,))]
    flat = torch.full((17,), torch.nan)
    views = [(parameters[0], flat[:12].view(3, 4)), (parameters[1], flat[12:])]
    expected = [torch.zeros_like(parameter) for parameter in parameters]
    for micro_index in range(3):
        for parameter, total in zip(parameters, expected, strict=True):
            parameter.grad = torch.randn(parameter.shape)
            total += parameter.grad
        _copy_gradients(views, zero_missing=True, accumulate=micro_index > 0)
    for (parameter, view), total in zip(views, expected, strict=True):
        torch.testing.assert_close(view, total, rtol=0, atol=0)
        assert parameter.grad is view
    assert flat[:17].isfinite().all()
