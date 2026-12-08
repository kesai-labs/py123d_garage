# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""Muon against a per-matrix Muon with torch's AdamW for the rest: the same updates, the orthogonalization, a checkpoint round trip."""

from __future__ import annotations

import copy
import io
import itertools
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.multiprocessing.spawn import spawn

from py123d_garage.config.schema.training.training_config import MuonLrAdjustment
from py123d_garage.training.muon import Muon, muon_lr_factor, newton_schulz_orthogonalize
from tests.cuda_warm_up import warm_up_cublas

_DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]
_LR = 1e-3
_WEIGHT_DECAY = 0.01
_MAX_NORM = 1.0
_MOMENTUM = 0.95


def _plain_muon(*args: Any, **kwargs: Any) -> Muon:
    """Muon with plain AdamW updates, as torch's AdamW the references run."""
    return Muon(*args, adamw_nesterov=False, **kwargs)


def _model(seed: int, device: str) -> nn.Module:
    torch.manual_seed(seed)
    model = nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1),
        nn.BatchNorm2d(8),
        nn.Flatten(),
        nn.Linear(8 * 4 * 4, 24),
        nn.ReLU(),
        nn.Linear(24, 5),
        nn.LayerNorm(5),
    )
    return model.to(device).to(memory_format=torch.channels_last)  # pyright: ignore[reportCallIssue]


def _groups(model: nn.Module) -> list[dict[str, object]]:
    """The matrices to Muon, the vectors to AdamW, as the optimizer's callers would split them."""
    return [
        {
            "params": [parameter for parameter in model.parameters() if parameter.ndim >= 2],
            "weight_decay": _WEIGHT_DECAY,
            "use_muon": True,
        },
        {"params": [parameter for parameter in model.parameters() if parameter.ndim < 2], "weight_decay": 0.0},
    ]


def _set_gradients(models: list[nn.Module], references: list[nn.Module], scale: float) -> None:
    """The same random gradients into the flat views and onto the reference parameters."""
    for model, reference in zip(models, references, strict=True):
        for parameter, reference_parameter in zip(model.parameters(), reference.parameters(), strict=True):
            gradient = torch.randn_like(parameter) * scale
            assert parameter.grad is not None
            parameter.grad.copy_(gradient)
            reference_parameter.grad = gradient.clone()


class _ReferenceMuon:
    """Keller Jordan's Muon one matrix at a time, after a clip_grad_norm_ over the whole model."""

    def __init__(self, parameters: Sequence[Tensor], nesterov: bool = True) -> None:
        self.parameters = list(parameters)
        self.nesterov = nesterov
        self.momenta = [torch.zeros_like(parameter) for parameter in parameters]
        self.lr = _LR

    @torch.no_grad()
    def step(self) -> None:
        for parameter, momentum in zip(self.parameters, self.momenta, strict=True):
            assert parameter.grad is not None
            gradient = parameter.grad
            momentum.lerp_(gradient, 1.0 - _MOMENTUM)
            direction = gradient.lerp(momentum, _MOMENTUM) if self.nesterov else momentum
            rows = parameter.shape[0]
            update = newton_schulz_orthogonalize(direction.reshape(rows, -1), 5)
            parameter.mul_(1.0 - self.lr * _WEIGHT_DECAY)
            factor = muon_lr_factor(rows, parameter.numel() // rows, MuonLrAdjustment.match_rms_adamw)
            parameter.sub_(update.reshape(parameter.shape).float() * self.lr * factor)


def _reference(models: list[nn.Module], nesterov: bool = True) -> tuple[_ReferenceMuon, torch.optim.AdamW]:
    matrices = [parameter for model in models for parameter in model.parameters() if parameter.ndim >= 2]
    vectors = [parameter for model in models for parameter in model.parameters() if parameter.ndim < 2]
    return _ReferenceMuon(matrices, nesterov), torch.optim.AdamW(vectors, lr=_LR, weight_decay=0.0)


def _assert_models_match(models: list[nn.Module], references: list[nn.Module], atol: float) -> None:
    for model, reference in zip(models, references, strict=True):
        for parameter, reference_parameter in zip(model.parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(parameter, reference_parameter, atol=atol, rtol=1e-4)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("nesterov", [True, False])
def test_matches_reference_muon_and_adamw_with_clipping(device: str, nesterov: bool) -> None:
    """Clipped and unclipped steps, a learning-rate change half way, two models with their own clipping norms."""
    models = [_model(0, device), _model(1, device)]
    references = copy.deepcopy(models)
    optimizer = _plain_muon(
        [_groups(model) for model in models],
        lr=_LR,
        momentum=_MOMENTUM,
        nesterov=nesterov,
        max_grad_norm=_MAX_NORM,
    )
    reference_muon, reference_adamw = _reference(references, nesterov)
    for step, scale in enumerate((1.0, 1e-3, 1.0, 10.0, 1e-3)):
        if step == 2:
            for group in [*optimizer.param_groups, *reference_adamw.param_groups]:
                group["lr"] = _LR / 2
            reference_muon.lr = _LR / 2
        torch.manual_seed(step)
        _set_gradients(models, references, scale)
        for reference in references:
            torch.nn.utils.clip_grad_norm_(reference.parameters(), _MAX_NORM)
        reference_muon.step()
        reference_adamw.step()
        optimizer.step()
        optimizer.zero_grad()
    _assert_models_match(models, references, atol=1e-5)


@pytest.mark.parametrize("shape", [(8, 32), (32, 8), (16, 16)])
@pytest.mark.parametrize(("spread", "steps"), [(None, 5), ((-2.0, 2.0), 10)])
def test_newton_schulz_flattens_the_singular_values(
    shape: tuple[int, int],
    spread: tuple[float, float] | None,
    steps: int,
) -> None:
    """
    Every singular value lands in about [0.7, 1.2], the band the coefficients aim for, wide, tall or square.

    A Gaussian matrix takes the default 5 steps; singular values over four decades need 10, since each step lifts a
    small one by about the leading coefficient.
    """
    torch.manual_seed(0)
    if spread is None:
        matrix = torch.randn(shape)
    else:
        left, _ = torch.linalg.qr(torch.randn(shape[0], shape[0]))
        right, _ = torch.linalg.qr(torch.randn(shape[1], shape[1]))
        rank = min(shape)
        diagonal = torch.zeros(shape)
        diagonal[range(rank), range(rank)] = torch.logspace(*spread, rank)
        matrix = left @ diagonal @ right
    orthogonalized = newton_schulz_orthogonalize(matrix, steps)
    assert orthogonalized.shape == shape
    assert orthogonalized.dtype == torch.bfloat16
    singular_values = torch.linalg.svdvals(orthogonalized.float())
    assert singular_values.min() > 0.6
    assert singular_values.max() < 1.25


def test_a_muon_group_moves_its_matrices_by_the_adjusted_rms_and_decays_them() -> None:
    """One step from zero momentum: decoupled decay, then an update of about 0.2 * lr of root mean square per element."""
    model = _model(0, "cpu")
    before = [parameter.detach().clone() for parameter in model.parameters()]
    optimizer = _plain_muon([_groups(model)], lr=_LR)
    _set_gradients([model], [copy.deepcopy(model)], 1.0)
    optimizer.step()
    for parameter, old in zip(model.parameters(), before, strict=True):
        if parameter.ndim < 2:
            continue
        moved = old * (1.0 - _LR * _WEIGHT_DECAY) - parameter.detach()
        rms = moved.square().mean().sqrt().item()
        assert 0.1 * _LR < rms < 0.3 * _LR, (tuple(parameter.shape), rms)


def test_adamw_groups_match_nadamw() -> None:
    """Without a Muon group Muon is NAdamW."""
    from py123d_garage.training.nadamw import NAdamW

    model = _model(0, "cpu")
    reference = copy.deepcopy(model)
    plain_groups = [{**group, "use_muon": False} for group in _groups(model)]
    optimizer = _plain_muon([plain_groups], lr=_LR, max_grad_norm=_MAX_NORM)
    reference_optimizer = NAdamW(
        [[{key: value for key, value in group.items() if key != "use_muon"} for group in _groups(reference)]],
        lr=_LR,
        nesterov=False,
        max_grad_norm=_MAX_NORM,
    )
    for step in range(3):
        torch.manual_seed(step)
        _set_gradients([model, reference], [copy.deepcopy(model), copy.deepcopy(reference)], 1.0)
        for parameter, reference_parameter in zip(model.parameters(), reference.parameters(), strict=True):
            assert parameter.grad is not None
            assert reference_parameter.grad is not None
            reference_parameter.grad.copy_(parameter.grad)
        optimizer.step()
        reference_optimizer.step()
    _assert_models_match([model], [reference], atol=0.0)


def test_state_dict_round_trip() -> None:
    """A restored optimizer continues exactly where the saved one was, its Muon settings and momenta included."""
    models = [_model(0, "cpu"), _model(1, "cpu")]
    optimizer = _plain_muon([_groups(model) for model in models], lr=_LR, momentum=0.9, max_grad_norm=_MAX_NORM)
    for step in range(3):
        torch.manual_seed(step)
        _set_gradients(models, copy.deepcopy(models), 1.0)
        optimizer.step()
    for group in optimizer.param_groups:
        group["lr"] = _LR / 4
    buffer = io.BytesIO()
    torch.save(optimizer.state_dict(), buffer)
    buffer.seek(0)
    saved = torch.load(buffer, map_location="cpu", weights_only=True)

    restored_models = copy.deepcopy(models)
    restored = _plain_muon([_groups(model) for model in restored_models], lr=_LR, max_grad_norm=_MAX_NORM)
    restored.load_state_dict(saved)
    assert all(group["lr"] == _LR / 4 for group in restored.param_groups)
    assert [group["momentum"] for group in restored.param_groups] == [0.9] * 4
    torch.manual_seed(7)
    _set_gradients(models, copy.deepcopy(models), 1.0)
    for restored_model, model in zip(restored_models, models, strict=True):
        for restored_parameter, parameter in zip(restored_model.parameters(), model.parameters(), strict=True):
            assert restored_parameter.grad is not None
            assert parameter.grad is not None
            restored_parameter.grad.copy_(parameter.grad)
    optimizer.step()
    restored.step()
    _assert_models_match(models, restored_models, atol=0.0)


def test_a_muon_group_keeps_no_second_moment_and_an_older_full_one_loads() -> None:
    """
    The second-moment buffer holds the AdamW groups only, and a checkpoint that has one value per parameter, as the
    optimizer saved it before, restores the same optimizer.
    """
    models = [_model(0, "cpu"), _model(1, "cpu")]
    optimizer = Muon([_groups(model) for model in models], lr=_LR, max_grad_norm=_MAX_NORM)
    for step in range(3):
        torch.manual_seed(step)
        _set_gradients(models, copy.deepcopy(models), 1.0)
        optimizer.step()
    state_dict = optimizer.state_dict()
    group_ranges = optimizer._group_ranges  # pyright: ignore[reportPrivateUsage]
    second_moment_ranges = optimizer._second_moment_ranges  # pyright: ignore[reportPrivateUsage]
    for model_index, (exp_avg, exp_avg_sq) in enumerate(
        zip(state_dict["state"]["exp_avgs"], state_dict["state"]["exp_avg_sqs"], strict=True),
    ):
        adamw_sizes = [
            end - start
            for (group_model, start, end), group in zip(group_ranges, optimizer.param_groups, strict=True)
            if group_model == model_index and not group["use_muon"]
        ]
        assert 0 < exp_avg_sq.numel() == sum(adamw_sizes) < exp_avg.numel()

    older = copy.deepcopy(state_dict)
    for model_index, exp_avg in enumerate(state_dict["state"]["exp_avgs"]):
        full = torch.full_like(exp_avg, torch.nan)
        for (group_model, start, end), second_moment_range in zip(group_ranges, second_moment_ranges, strict=True):
            if group_model == model_index and second_moment_range is not None:
                full[start:end] = state_dict["state"]["exp_avg_sqs"][model_index][slice(*second_moment_range)]
        older["state"]["exp_avg_sqs"][model_index] = full
    restored = Muon([_groups(model) for model in copy.deepcopy(models)], lr=_LR, max_grad_norm=_MAX_NORM)
    restored.load_state_dict(older)
    for saved, loaded in zip(
        state_dict["state"]["exp_avg_sqs"],
        restored.state_dict()["state"]["exp_avg_sqs"],
        strict=True,
    ):
        torch.testing.assert_close(loaded, saved, rtol=0, atol=0)

    optimizer.clear_moments(list(models[0].parameters()))
    after = optimizer.state_dict()["state"]
    for name in ("exp_avgs", "exp_avg_sqs"):
        assert not after[name][0].any()
        assert after[name][1].any()


@pytest.mark.parametrize("device", _DEVICES)
def test_matrices_of_one_shape_step_together_as_they_would_one_by_one(device: str) -> None:
    """Equal shapes share one batched orthogonalization: four linears, two channels-last convolutions, one odd shape."""
    torch.manual_seed(0)
    model = nn.Sequential(
        *[nn.Linear(16, 16, bias=False) for _ in range(4)],
        nn.Conv2d(4, 8, 3, bias=False),
        nn.Conv2d(4, 8, 3, bias=False),
        nn.Linear(16, 40, bias=False),
    ).to(device)
    for layer in (model[4], model[5]):
        layer.to(memory_format=torch.channels_last)  # pyright: ignore[reportCallIssue]
    reference = copy.deepcopy(model)
    optimizer = _plain_muon(
        [[{"params": list(model.parameters()), "weight_decay": _WEIGHT_DECAY, "use_muon": True}]],
        lr=_LR,
        momentum=_MOMENTUM,
    )
    reference_muon = _ReferenceMuon(list(reference.parameters()))
    for step in range(3):
        torch.manual_seed(step)
        _set_gradients([model], [reference], 1.0)
        optimizer.step()
        reference_muon.step()
    _assert_models_match([model], [reference], atol=1e-5)


def test_a_muon_group_with_row_blocks_orthogonalizes_each_block_on_its_own() -> None:
    """A fused query, key and value projection steps as the three projections stepped one by one."""
    torch.manual_seed(0)
    fused = nn.Linear(16, 3 * 16, bias=False)
    separate = [nn.Linear(16, 16, bias=False) for _ in range(3)]
    for block, linear in enumerate(separate):
        linear.weight.data.copy_(fused.weight.data[16 * block : 16 * (block + 1)])
    optimizer = _plain_muon(
        [[{"params": [fused.weight], "weight_decay": _WEIGHT_DECAY, "use_muon": True, "row_blocks": 3}]],
        lr=_LR,
        momentum=_MOMENTUM,
    )
    reference = _ReferenceMuon([linear.weight for linear in separate])
    for step in range(3):
        torch.manual_seed(step)
        gradient = torch.randn(3 * 16, 16)
        assert fused.weight.grad is not None
        fused.weight.grad.copy_(gradient)
        for block, linear in enumerate(separate):
            linear.weight.grad = gradient[16 * block : 16 * (block + 1)].clone()
        optimizer.step()
        reference.step()
    torch.testing.assert_close(
        fused.weight.data,
        torch.cat([linear.weight.data for linear in separate]),
        atol=1e-5,
        rtol=1e-4,
    )


def test_a_muon_group_rejects_rows_that_do_not_split_into_its_blocks() -> None:
    with pytest.raises(AssertionError, match="do not split into 3 row blocks"):
        _plain_muon(
            [[{"params": [nn.Parameter(torch.zeros(8, 4))], "weight_decay": 0.0, "use_muon": True, "row_blocks": 3}]],
            lr=_LR,
        )


def test_a_muon_group_rejects_vectors() -> None:
    model = _model(0, "cpu")
    with pytest.raises(AssertionError, match="Muon orthogonalizes matrices"):
        _plain_muon([[{"params": list(model.parameters()), "use_muon": True}]], lr=_LR)


def test_handed_out_updates_run_with_grad_enabled() -> None:
    """
    The graph updates run as the captured training step calls them, outside no_grad, and match the reference.

    The CPU twin of the CUDA graph test below: the step called them with autograd on, so an in-place write to a
    parameter (a leaf that requires grad) failed at capture.
    """
    models = [_model(0, "cpu"), _model(1, "cpu")]
    references = copy.deepcopy(models)
    optimizer = _plain_muon([_groups(model) for model in models], lr=_LR, momentum=_MOMENTUM, max_grad_norm=_MAX_NORM)
    reference_muon, reference_adamw = _reference(references)
    updates = optimizer.graph_updates()
    assert torch.is_grad_enabled()
    for step, scale in enumerate((1.0, 1e-3, 10.0)):
        torch.manual_seed(step)
        _set_gradients(models, references, scale)
        for reference in references:
            torch.nn.utils.clip_grad_norm_(reference.parameters(), _MAX_NORM)
        reference_muon.step()
        reference_adamw.step()
        optimizer.load_hyperparameters()
        for update in updates:
            update()
        optimizer.step()
    _assert_models_match(models, references, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need the GPU")
def test_recorded_updates_replay_with_the_current_learning_rate() -> None:
    """The updates recorded into a CUDA graph follow load_hyperparameters: a moving learning rate and the step count."""
    models = [_model(0, "cuda"), _model(1, "cuda")]
    references = copy.deepcopy(models)
    optimizer = _plain_muon([_groups(model) for model in models], lr=_LR, momentum=_MOMENTUM, max_grad_norm=_MAX_NORM)
    reference_muon, reference_adamw = _reference(references)
    updates = optimizer.graph_updates()
    graph = torch.cuda.CUDAGraph()
    side_stream = torch.cuda.Stream()
    side_stream.wait_stream(torch.cuda.current_stream())
    warm_up_cublas(side_stream)
    with torch.cuda.graph(graph, stream=side_stream):
        for update in updates:
            update()
    torch.cuda.current_stream().wait_stream(side_stream)
    for step, scale in enumerate((1.0, 1e-3, 10.0, 1.0)):
        if step == 2:
            for group in [*optimizer.param_groups, *reference_adamw.param_groups]:
                group["lr"] = _LR / 2
            reference_muon.lr = _LR / 2
        torch.manual_seed(step)
        _set_gradients(models, references, scale)
        for reference in references:
            torch.nn.utils.clip_grad_norm_(reference.parameters(), _MAX_NORM)
        reference_muon.step()
        reference_adamw.step()
        optimizer.load_hyperparameters()
        graph.replay()
        optimizer.step()
    torch.cuda.synchronize()
    _assert_models_match(models, references, atol=1e-5)


def _stacked_model(seed: int, device: str) -> nn.Module:
    """Five matrices of one shape, one bucket split unevenly over two or three ranks, and one bucket of one."""
    torch.manual_seed(seed)
    return nn.Sequential(*[nn.Linear(16, 16) for _ in range(5)], nn.Linear(16, 32)).to(device)


def _sharded_against_single_rank(rank: int, world_size: int, init_file: str, device: str) -> None:
    """One rank of the sharded test: the sharded optimizer and an unsharded one take the same gradients."""
    if device == "cuda":
        torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl" if device == "cuda" else "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    graph: torch.cuda.CUDAGraph | None = None
    try:
        models = [_stacked_model(seed, device) for seed in range(2)]
        singles = copy.deepcopy(models)
        sharded = _plain_muon(
            [_groups(model) for model in models],
            lr=_LR,
            momentum=_MOMENTUM,
            max_grad_norm=_MAX_NORM,
            orthogonalization_group=dist.group.WORLD,
        )
        single = _plain_muon([_groups(model) for model in singles], lr=_LR, momentum=_MOMENTUM, max_grad_norm=_MAX_NORM)
        updates = sharded.graph_updates()
        graph = torch.cuda.CUDAGraph() if device == "cuda" else None
        if graph is not None:
            side_stream = torch.cuda.Stream()
            side_stream.wait_stream(torch.cuda.current_stream())
            warm_up_cublas(side_stream)
            with torch.cuda.graph(graph, stream=side_stream, capture_error_mode="thread_local"):
                for update in updates:
                    update()
            torch.cuda.current_stream().wait_stream(side_stream)
        for step, scale in enumerate((1.0, 1e-3, 10.0)):
            generator = torch.Generator().manual_seed(step)
            for model, single_model in zip(models, singles, strict=True):
                for parameter, single_parameter in zip(model.parameters(), single_model.parameters(), strict=True):
                    gradient = torch.randn(parameter.shape, generator=generator).to(device) * scale
                    assert parameter.grad is not None
                    assert single_parameter.grad is not None
                    parameter.grad.copy_(gradient)
                    single_parameter.grad.copy_(gradient)
            sharded.load_hyperparameters()
            if graph is not None:
                graph.replay()
            else:
                for update in updates:
                    update()
            sharded.step()
            single.step()
        if device == "cuda":
            torch.cuda.synchronize()
        _assert_models_match(models, singles, atol=1e-5)
    finally:
        # A live graph holding the recorded all-gather keeps NCCL's teardown waiting.
        if graph is not None:
            graph.reset()
        dist.destroy_process_group()


@pytest.mark.parametrize("world_size", [2, 3])
def test_sharded_orthogonalization_matches_one_rank(world_size: int, tmp_path: Path) -> None:
    """Ranks that share the Newton-Schulz work end with the parameters one rank computing all of it reaches."""
    spawn(
        _sharded_against_single_rank,
        args=(world_size, str(tmp_path / "init"), "cpu"),
        nprocs=world_size,
    )


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="NCCL needs a GPU per rank")
def test_sharded_orthogonalization_replays_in_a_cuda_graph(tmp_path: Path) -> None:
    """The all-gather recorded with the updates into a CUDA graph, as the captured training step runs it."""
    spawn(
        _sharded_against_single_rank,
        args=(2, str(tmp_path / "init"), "cuda"),
        nprocs=2,
    )


def _blocked_model(seed: int) -> nn.Module:
    """A fused projection and a channels-last kernel of three row blocks each, and plain matrices."""
    torch.manual_seed(seed)
    model = nn.Sequential(
        nn.Linear(16, 48, bias=False),
        nn.Conv2d(4, 24, 3, bias=False),
        nn.Conv2d(16, 16, 1),
        nn.Linear(16, 16),
        nn.Linear(16, 32),
    )
    return model.to(memory_format=torch.channels_last)  # pyright: ignore[reportCallIssue]


def _blocked_groups(model: nn.Module) -> list[dict[str, object]]:
    fused, kernel, *others = model.children()
    other_parameters = [parameter for layer in others for parameter in layer.parameters()]
    return [
        {"params": list(fused.parameters()), "weight_decay": _WEIGHT_DECAY, "use_muon": True, "row_blocks": 3},
        {"params": list(kernel.parameters()), "weight_decay": _WEIGHT_DECAY, "use_muon": True, "row_blocks": 3},
        {
            "params": [parameter for parameter in other_parameters if parameter.ndim >= 2],
            "weight_decay": _WEIGHT_DECAY,
            "use_muon": True,
        },
        {"params": [parameter for parameter in other_parameters if parameter.ndim < 2], "weight_decay": 0.0},
    ]


@pytest.mark.parametrize("world_size", [5, 7, 9])
def test_row_blocks_of_one_matrix_on_different_ranks_match_one_rank(
    world_size: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    A matrix whose row blocks go to different ranks, one that lies in the buffer row after row and a channels-last
    kernel, steps as on one rank; with nine ranks one of them gets no block.

    Every rank runs in this process, with an all-gather that reads the other ranks' send buffers.
    """
    # Without a call's cost the cut follows the blocks' work alone, which for these shapes falls inside both matrices.
    monkeypatch.setattr("py123d_garage.training.muon._CALL_COST", 0)
    ranks: list[Muon] = []

    def all_gather(gathered: Tensor, sent: Tensor, group: object = None) -> None:
        for rank in ranks:
            for model_index, sent_of_rank in enumerate(rank._sent):  # pyright: ignore[reportPrivateUsage]
                if sent_of_rank is sent:
                    gathered.copy_(
                        torch.cat([other._sent[model_index] for other in ranks]),  # pyright: ignore[reportPrivateUsage]
                    )

    monkeypatch.setattr(dist, "get_world_size", lambda group=None: world_size)
    ranks_built = itertools.count()
    monkeypatch.setattr(dist, "get_rank", lambda group=None: next(ranks_built))
    monkeypatch.setattr(dist, "all_gather_into_tensor", all_gather)
    models_of_ranks = [[_blocked_model(seed) for seed in range(2)] for _ in range(world_size)]
    ranks.extend(
        _plain_muon(
            [_blocked_groups(model) for model in models],
            lr=_LR,
            momentum=_MOMENTUM,
            max_grad_norm=_MAX_NORM,
            orthogonalization_group=MagicMock(spec=dist.ProcessGroup),
        )
        for models in models_of_ranks
    )
    assert [rank._shard_index for rank in ranks] == list(range(world_size))  # pyright: ignore[reportPrivateUsage]
    cut_matrices = {
        piece.parameter.is_contiguous()
        for piece in ranks[0]._pieces[0]  # pyright: ignore[reportPrivateUsage]
        if piece.first_row > 0
    }
    assert cut_matrices == {True, False}
    singles = [_blocked_model(seed) for seed in range(2)]
    single = _plain_muon(
        [_blocked_groups(model) for model in singles],
        lr=_LR,
        momentum=_MOMENTUM,
        max_grad_norm=_MAX_NORM,
    )
    updates_of_ranks = [rank.graph_updates() for rank in ranks]
    for step, scale in enumerate((1.0, 1e-3, 10.0)):
        generator = torch.Generator().manual_seed(step)
        for copies in zip(singles, *models_of_ranks, strict=True):
            for parameters in zip(*(copy_of_model.parameters() for copy_of_model in copies), strict=True):
                gradient = torch.randn(parameters[0].shape, generator=generator) * scale
                for parameter in parameters:
                    assert parameter.grad is not None
                    parameter.grad.copy_(gradient)
        for rank, updates in zip(ranks, updates_of_ranks, strict=True):
            rank.load_hyperparameters()
            for update in updates:
                update()
        for rank in ranks:
            rank.step()
        single.step()
    for models in models_of_ranks:
        _assert_models_match(models, singles, atol=1e-5)
