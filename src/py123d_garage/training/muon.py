# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""
Muon on NAdamW's flat buffers: orthogonalized momentum for the matrix groups, NAdamW for the rest.

Muon, after Keller Jordan's reference (github.com/KellerJordan/Muon): each step a weight matrix's momentum of the
clipped gradient, with Nesterov's look-ahead, is replaced by its nearest semi-orthogonal matrix through a quintic
Newton-Schulz iteration in bfloat16, and the parameter moves along it. A param group with use_muon set takes these
updates; every other group keeps NAdamW's, as Muon leaves biases, norms, embeddings and output heads to AdamW.
"""

from __future__ import annotations

import dataclasses
import functools
import itertools
from collections.abc import Callable, Sequence
from typing import Any, cast

import torch
import torch.distributed as dist
from torch import Tensor
from typing_extensions import override

from py123d_garage.common.kernelizable import kernelizable
from py123d_garage.config.schema.training.training_config import MuonLrAdjustment
from py123d_garage.training.nadamw import NAdamW

# The quintic's coefficients from Keller Jordan's reference, which push every singular value into roughly [0.7, 1.2]
# within a few steps rather than converging exactly.
_NEWTON_SCHULZ_COEFFICIENTS = (3.4445, -4.7750, 2.0315)
# Guards the Frobenius normalization against a zero matrix.
_NORMALIZATION_EPS = 1e-7
# Moonlight's factor that gives the orthogonalized update about AdamW's root mean square (arXiv:2502.16982), so the
# AdamW learning rate and weight decay carry over.
_MATCH_ADAMW_RMS = 0.2
# The cost model that cuts a model's blocks into one run per rank, in matrix products, fitted to an H100 and an
# RTX 5090: what the elementwise passes over a block cost per element, and what one batched Newton-Schulz call costs in
# launches, whatever it holds.
_ELEMENT_COST = 1024
_CALL_COST = 2**30


@kernelizable
def newton_schulz_orthogonalize(matrix: Tensor, steps: int) -> Tensor:
    """
    Approximate the semi-orthogonal factor U V^T of a matrix's singular value decomposition.

    Args:
        matrix: the matrix, rows by columns
        steps: the quintic Newton-Schulz iterations

    Returns:
        the approximately orthogonalized matrix in bfloat16, of the input's shape
    """
    a, b, c = _NEWTON_SCHULZ_COEFFICIENTS
    transposed = matrix.size(-2) > matrix.size(-1)
    x: Tensor = matrix.bfloat16()
    if transposed:
        x = x.transpose(-2, -1)
    # Below one spectral norm, where the iteration converges: the Frobenius norm bounds it.
    frobenius: Tensor = x.square().sum(dim=(-2, -1), keepdim=True).sqrt()
    x = x / (frobenius + _NORMALIZATION_EPS)
    for _ in range(steps):
        gram: Tensor = x @ x.transpose(-2, -1)
        polynomial: Tensor = b * gram + c * gram @ gram
        x = a * x + polynomial @ x
    return x.transpose(-2, -1) if transposed else x


def muon_lr_factor(rows: int, columns: int, adjustment: MuonLrAdjustment) -> float:
    """
    Scale a matrix's learning rate by its shape.

    Args:
        rows: the matrix's rows, the parameter's first dimension
        columns: its columns, the product of the parameter's other dimensions
        adjustment: match_rms_adamw for 0.2 sqrt(max(rows, columns)), Moonlight's AdamW-like update size;
            original for sqrt(max(1, rows / columns)), Keller Jordan's

    Returns:
        the factor the group's learning rate is multiplied by for this matrix
    """
    if adjustment == MuonLrAdjustment.match_rms_adamw:
        return _MATCH_ADAMW_RMS * max(rows, columns) ** 0.5
    return max(1.0, rows / columns) ** 0.5


@dataclasses.dataclass
class _Piece:
    """Consecutive row blocks of one matrix that one rank orthogonalizes."""

    group_index: int
    rows: int
    columns: int
    parameter: Tensor
    # The matrix's first element in its model's flat buffers.
    start: int
    first_row: int
    last_row: int
    shard: int
    # The piece's first element in its rank's send buffer.
    offset: int

    def of(self, buffer: Tensor, start: int) -> Tensor:
        """
        View the piece's rows in a flat buffer that holds the matrix in the parameter's own strides.

        Args:
            buffer: the flat buffer
            start: the matrix's first element in the buffer

        Returns:
            the rows, shaped like the parameter after its first dimension
        """
        matrix = buffer[start : start + self.parameter.numel()]
        return matrix.as_strided(self.parameter.shape, self.parameter.stride())[self.first_row : self.last_row]


class Muon(NAdamW):
    """
    Muon for the param groups with use_muon, NAdamW for the others, over the same flat buffers.

    Clipping, the parameter averages, clear_moments, the CUDA graph hooks and the state dict are NAdamW's; a Muon
    group keeps its momentum in the first-moment buffer and leaves its range of the second-moment buffer unused.
    Like NAdamW's, the updates cover the parameters that require a gradient: a frozen matrix is neither orthogonalized
    nor stepped.
    Every parameter of a Muon group must have at least two dimensions; one with more is orthogonalized as its first
    dimension by the product of the others, as a convolution's output channels by its inputs and kernel. A group's
    row_blocks splits each of its matrices into that many equal row blocks, orthogonalized and scaled one by one, as
    the query, key and value of a fused projection are three matrices.

    With an orthogonalization group, a model's row blocks, bucket after bucket, are cut into one run per rank of about
    equal Newton-Schulz work, so a rank runs few buckets rather than a slice of every one, and one all-gather per model
    hands every rank all of them; every rank still updates its full momentum, so the ranks stay identical.
    The all-gather is never recorded into a CUDA graph: graph_updates hands out the work up to the send buffer, and
    step runs the all-gathers as plain calls and then the parameter updates, recorded into a graph of the optimizer's
    own. A collective inside the training step's graph is at the mercy of the driver and NCCL (on RTX PRO 6000 nodes
    the driver's graph launch segfaulted at the first replay); a plain all-gather between two graphs runs anywhere.
    """

    def __init__(
        self,
        model_param_groups: Sequence[Sequence[dict[str, Any]]],
        lr: float,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        lr_adjustment: MuonLrAdjustment = MuonLrAdjustment.match_rms_adamw,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        max_grad_norm: float | None = None,
        gradient_pool: torch.cuda.MemPool | None = None,
        ema_decays: Sequence[float] = (),
        adamw_nesterov: bool = True,
        orthogonalization_group: dist.ProcessGroup | None = None,
    ) -> None:
        """
        Initializes the optimizer and moves the parameters into the flat buffers.

        Args:
            model_param_groups: per model, its param groups as torch.optim.AdamW takes them, with use_muon true on
                the groups Muon updates; momentum, nesterov, ns_steps, lr_adjustment and row_blocks may be set per
                group.
            lr: learning rate; the schedulers move it per group.
            momentum: the Muon groups' momentum.
            nesterov: whether a Muon group orthogonalizes the Nesterov look-ahead rather than the momentum itself.
            ns_steps: Newton-Schulz iterations per orthogonalization.
            lr_adjustment: how a matrix's shape scales its learning rate, see muon_lr_factor.
            betas: the AdamW groups' running-average factors of the gradient and of its square.
            eps: added to the root of the AdamW groups' second moment.
            max_grad_norm: every model's gradient is scaled to at most this norm before the update; None clips nothing.
            gradient_pool: the memory pool the gradient buffers are allocated from; None uses the caching allocator.
            ema_decays: decays per step of exponential moving averages of every model's parameters, one more buffer
                per model and decay; empty keeps no average.
            adamw_nesterov: Nesterov's look-ahead in the AdamW groups (NAdamW's nesterov); nesterov above is Muon's.
            orthogonalization_group: the ranks that share the Newton-Schulz work, one node's; every rank of the group
                builds the optimizer at once, as it runs one all-gather to set up the communicator. None orthogonalizes
                every matrix on this rank.
        """
        super().__init__(
            model_param_groups,
            lr=lr,
            betas=betas,
            eps=eps,
            max_grad_norm=max_grad_norm,
            gradient_pool=gradient_pool,
            ema_decays=ema_decays,
            nesterov=adamw_nesterov,
        )
        for group in self.param_groups:
            group.setdefault("use_muon", False)
            group.setdefault("momentum", momentum)
            group.setdefault("nesterov", nesterov)
            group.setdefault("ns_steps", ns_steps)
            # The plain string: a checkpoint loads with weights_only, which refuses an Enum.
            group.setdefault("lr_adjustment", MuonLrAdjustment(lr_adjustment).value)
            group.setdefault("row_blocks", 1)
            if group["use_muon"]:
                low_rank = [tuple(parameter.shape) for parameter in group["params"] if parameter.ndim < 2]
                assert not low_rank, f"Muon orthogonalizes matrices; leave these shapes to an AdamW group: {low_rank}"
                blocks = cast(int, group["row_blocks"])
                uneven = [tuple(parameter.shape) for parameter in group["params"] if parameter.shape[0] % blocks]
                assert not uneven, f"these shapes do not split into {blocks} row blocks: {uneven}"
                # Refuses an unknown adjustment now rather than at the first step.
                muon_lr_factor(1, 1, MuonLrAdjustment(group["lr_adjustment"]))
        self._orthogonalization_group = orthogonalization_group
        self._num_shards = 1 if orthogonalization_group is None else dist.get_world_size(orthogonalization_group)
        self._shard_index = 0 if orthogonalization_group is None else dist.get_rank(orthogonalization_group)
        # Per model, its trainable Muon matrices as pieces, bucket after bucket: a bucket holds one group's row blocks
        # of one shape, which one batched Newton-Schulz call orthogonalizes, as one call per matrix is bound by
        # launches on the GPU. The update writes the flat buffers like NAdamW's kernel, never the parameter itself,
        # which autograd refuses to modify in place outside no_grad, as the captured training step runs the update.
        self._pieces: list[list[_Piece]] = []
        # Per model, this rank's orthogonalized blocks, and every rank's in rank order; a rank with less than the
        # largest share leaves the end of its send buffer at zero.
        self._sent: list[Tensor] = []
        self._gathered: list[Tensor] = []
        # The parameter updates after the all-gathers, recorded at the first graphed step; see step.
        self._apply_graph: torch.cuda.CUDAGraph | None = None
        self._select_trainable_matrices()
        # The first step would otherwise set the communicator up in the middle of training.
        if orthogonalization_group is not None:
            for sent, gathered in zip(self._sent, self._gathered, strict=True):
                dist.all_gather_into_tensor(  # pyright: ignore[reportUnknownMemberType]
                    gathered,
                    sent,
                    group=orthogonalization_group,
                )

    @override
    def select_trainable_parameters(self) -> None:
        """
        Make the updates cover the parameters that require a gradient now, and drop the recorded parameter updates.
        """
        super().select_trainable_parameters()
        self._select_trainable_matrices()

    def _select_trainable_matrices(self) -> None:
        """Bucket every model's trainable Muon matrices and cut their row blocks into one run per rank."""
        buckets: list[dict[tuple[int, int, int], list[Tensor]]] = [{} for _ in self._flat_params]
        for group_index, group in enumerate(self.param_groups):
            if not group["use_muon"]:
                continue
            blocks = cast(int, group["row_blocks"])
            for parameter in cast(list[Tensor], group["params"]):
                if parameter.requires_grad:
                    bucket = (group_index, parameter.shape[0] // blocks, parameter.numel() // parameter.shape[0])
                    buckets[self._group_ranges[group_index][0]].setdefault(bucket, []).append(parameter)
        self._pieces = []
        self._sent = []
        self._gathered = []
        for buckets_of_model in buckets:
            # A block's matrix products per Newton-Schulz step grow with its short side squared times its long, the
            # elementwise passes with its elements.
            costs = {bucket: (min(bucket[1:]) + _ELEMENT_COST) * bucket[1] * bucket[2] for bucket in buckets_of_model}
            total_cost = sum(
                _CALL_COST + costs[bucket] * sum(parameter.shape[0] // bucket[1] for parameter in parameters)
                for bucket, parameters in buckets_of_model.items()
            )
            cost_before = 0
            send_sizes = [0] * self._num_shards
            pieces: list[_Piece] = []
            for (group_index, rows, columns), parameters in buckets_of_model.items():
                # The bucket's first block carries its call.
                cost = _CALL_COST + costs[group_index, rows, columns]
                for parameter in parameters:
                    start = self._locate(parameter)[1]
                    for first_row in range(0, parameter.shape[0], rows):
                        shard = (2 * cost_before + cost) * self._num_shards // (2 * total_cost)
                        cost_before += cost
                        cost = costs[group_index, rows, columns]
                        last = pieces[-1] if pieces else None
                        if last is not None and last.parameter is parameter and last.shard == shard:
                            last.last_row += rows
                        else:
                            pieces.append(
                                _Piece(
                                    group_index,
                                    rows,
                                    columns,
                                    parameter,
                                    start,
                                    first_row,
                                    first_row + rows,
                                    shard,
                                    send_sizes[shard],
                                ),
                            )
                        send_sizes[shard] += rows * columns
            sent = torch.zeros(max(send_sizes), dtype=torch.bfloat16, device=self._flat_params[0].device)
            self._pieces.append(pieces)
            self._sent.append(sent)
            self._gathered.append(
                sent if self._orthogonalization_group is None else sent.new_zeros(self._num_shards * sent.numel()),
            )
        # Recorded on the layout it replaces.
        self._apply_graph = None

    @override
    def _keeps_second_moment(self, group: dict[str, Any]) -> bool:
        """
        Tell whether a param group's update reads a second moment.

        Args:
            group: the param group

        Returns:
            False for a Muon group, whose update reads only its momentum
        """
        return not group.get("use_muon", False)

    @override
    def _update(self, model_index: int) -> None:
        """
        Clip and update one model: NAdamW's kernel for its AdamW groups, Muon for its Muon groups.

        Muon runs in three passes over the model's buckets: the momentum and this rank's shard of the Newton-Schulz
        orthogonalization into the send buffer, one all-gather within the orthogonalization group, then the decay and
        the step along every block's orthogonalized update.

        Args:
            model_index: the model to update
        """
        self._orthogonalize(model_index)
        self._gather(model_index)
        self._apply(model_index)

    def _orthogonalize(self, model_index: int) -> None:
        """
        Clip one model's gradient, update its AdamW groups and write this rank's share of its Muon updates.

        Args:
            model_index: the model to update
        """
        scale = self._clip_scale(model_index)
        # 1, or 0 for a skipped step, which keeps the momenta and, in _apply, the parameters.
        applies = self._step_applies[model_index]
        flat_grads = self._flat_grads[model_index]
        momenta = self._exp_avgs[model_index]
        # Per Muon group, what its matrices are orthogonalized from, laid out like the group's range of the buffers.
        directions: dict[int, Tensor] = {}
        for group_index, (group_model, group_start, group_end) in enumerate(self._group_ranges):
            if group_model != model_index:
                continue
            group = self.param_groups[group_index]
            ranges = self._trainable_ranges[group_index]
            if not group["use_muon"]:
                for start, end in ranges:
                    self._launch(group_index, start, end, scale)
                continue
            if not ranges:
                continue
            momentum = cast(float, group["momentum"])
            nesterov = cast(bool, group["nesterov"])
            weight = applies * (1.0 - momentum)
            scaled = flat_grads.new_empty(group_end - group_start)
            for start, end in ranges:
                scaled_range = scaled[start - group_start : end - group_start]
                torch.mul(flat_grads[start:end], scale, out=scaled_range)
                momenta[start:end].lerp_(scaled_range, weight)
                if nesterov:
                    scaled_range.lerp_(momenta[start:end], momentum)
            directions[group_index] = scaled if nesterov else momenta[group_start:group_end]
        sent = self._sent[model_index]
        own_pieces = [piece for piece in self._pieces[model_index] if piece.shard == self._shard_index]
        for (group_index, rows, columns), pieces_of_bucket in itertools.groupby(
            own_pieces,
            key=lambda piece: (piece.group_index, piece.rows, piece.columns),
        ):
            pieces = list(pieces_of_bucket)
            group_start = self._group_ranges[group_index][1]
            blocks = [
                piece.of(directions[group_index], piece.start - group_start).reshape(-1, rows, columns)
                for piece in pieces
            ]
            stacked = blocks[0] if len(blocks) == 1 else torch.cat(blocks)
            sent[pieces[0].offset : pieces[0].offset + stacked.numel()].view(stacked.shape).copy_(
                newton_schulz_orthogonalize(stacked, cast(int, self.param_groups[group_index]["ns_steps"])),
            )

    def _gather(self, model_index: int) -> None:
        """
        Collect every rank's share of one model's orthogonalized updates; nothing to do without a group.

        Args:
            model_index: the model whose send buffer is gathered
        """
        sent = self._sent[model_index]
        if self._orthogonalization_group is not None and sent.numel():
            dist.all_gather_into_tensor(  # pyright: ignore[reportUnknownMemberType]
                self._gathered[model_index],
                sent,
                group=self._orthogonalization_group,
            )

    def _apply(self, model_index: int) -> None:
        """
        Decay one model's Muon parameters, step them along the gathered updates, then the pull toward the start values
        and the parameter averages.

        Args:
            model_index: the model to update
        """
        flat_params = self._flat_params[model_index]
        send_size = self._sent[model_index].numel()
        updates = self._gathered[model_index].to(flat_params.dtype)
        # The learning rate is read on the device, so a recorded update replays with the current schedule.
        # Times 0 for a skipped step: no decay and no step.
        lrs: dict[int, Tensor] = {}
        for group_index, (group_model, _, _) in enumerate(self._group_ranges):
            group = self.param_groups[group_index]
            ranges = self._trainable_ranges[group_index]
            if group_model != model_index or not group["use_muon"] or not ranges:
                continue
            lrs[group_index] = self._hyperparameters[group_index, 0] * self._step_applies[model_index]
            decay = torch.rsub(lrs[group_index] * cast(float, group["weight_decay"]), 1.0)
            for start, end in ranges:
                flat_params[start:end].mul_(decay)
        for (group_index, rows, columns), pieces_of_bucket in itertools.groupby(
            self._pieces[model_index],
            key=lambda piece: (piece.group_index, piece.rows, piece.columns),
        ):
            pieces = list(pieces_of_bucket)
            # A bucket that goes on in the next rank's send buffer is the last in this one, so between its first and
            # its last element lie only its own blocks and zeros.
            first = pieces[0].shard * send_size + pieces[0].offset
            last = pieces[-1].shard * send_size + pieces[-1].offset
            last += (pieces[-1].last_row - pieces[-1].first_row) * columns
            adjustment = MuonLrAdjustment(self.param_groups[group_index]["lr_adjustment"])
            updates[first:last].mul_(lrs[group_index] * muon_lr_factor(rows, columns, adjustment))
        # Matrices that lie in the buffer row after row step in one call; a channels-last kernel steps on its own.
        flat_targets: list[Tensor] = []
        flat_updates: list[Tensor] = []
        for piece in self._pieces[model_index]:
            first = piece.shard * send_size + piece.offset
            update = updates[first : first + (piece.last_row - piece.first_row) * piece.columns]
            if piece.parameter.is_contiguous():
                first_element = piece.start + piece.first_row * piece.columns
                flat_targets.append(flat_params[first_element : first_element + update.numel()])
                flat_updates.append(update)
            else:
                target = piece.of(flat_params, piece.start)
                target.sub_(update.view(target.shape))
        if flat_targets:
            torch._foreach_sub_(flat_targets, flat_updates)  # pyright: ignore[reportPrivateImportUsage]
        self._settle(model_index)

    @override
    def graph_updates(self) -> list[Callable[[], None]]:
        """
        Hand out each model's update to record after its backward; with an orthogonalization group, the part of it
        before the all-gather, which step then finishes.

        Returns:
            one update callable per model
        """
        updates = super().graph_updates()
        if self._orthogonalization_group is None:
            return updates
        return [functools.partial(self._orthogonalize, model_index) for model_index in range(len(self._flat_params))]

    @override
    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> float | None:  # pyright: ignore[reportIncompatibleMethodOverride]
        """
        NAdamW's step; after a recorded step with an orthogonalization group, the all-gathers and the parameter updates.
        """
        if self._graphed and self._orthogonalization_group is not None:
            models = range(len(self._flat_params))
            for model_index in models:
                self._gather(model_index)
            if not self._flat_params[0].is_cuda:
                for model_index in models:
                    self._apply(model_index)
            else:
                if self._apply_graph is None:
                    self._apply_graph = torch.cuda.CUDAGraph()
                    # thread_local: the loader's pin-memory thread keeps making CUDA calls while this thread records.
                    with torch.cuda.graph(self._apply_graph, capture_error_mode="thread_local"):
                        for model_index in models:
                            self._apply(model_index)
                self._apply_graph.replay()
        return super().step(closure)
