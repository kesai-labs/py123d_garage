# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""One seed's policy forward and loss, and the CUDA graph that runs every seed's step, concurrently or in series."""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Callable, Mapping, Sequence
from typing import cast

import torch
import torch.distributed as dist
from torch import Tensor
from torch._dynamo.eval_frame import OptimizedModule

from py123d_garage.api.abstract_policy import AnyPolicy
from py123d_garage.api.abstract_policy_tensors import (
    AbstractFeatures,
    AbstractLabels,
    AbstractPredictions,
    NavigationConditioning,
)

LOG = logging.getLogger(__name__)

# Eager passes before the recording: cuDNN's algorithm search, the allocator and the NCCL communicators warm up.
_WARMUP_PASSES = 2

SeedInputs = tuple[AbstractFeatures, AbstractLabels, NavigationConditioning]


def to_channels_last(tensor: Tensor) -> Tensor:
    """
    Convert a 4D (N, C, H, W) tensor to channels-last memory format, leaving other tensors as they are.

    Args:
        tensor: the tensor to convert

    Returns:
        the channels-last tensor, or the input when it is not 4D
    """
    if tensor.dim() != 4:
        return tensor
    return tensor.to(memory_format=torch.channels_last)


def policy_forward_and_loss(
    policy: AnyPolicy | OptimizedModule,
    features: AbstractFeatures,
    labels: AbstractLabels,
    navigation: NavigationConditioning,
    loss_weights: Mapping[str, float | Tensor],
    channels_last: bool,
) -> tuple[Tensor, dict[str, Tensor], AbstractPredictions]:
    """
    Run one policy's forward and loss on already augmented features.

    Args:
        policy: the policy to run
        features: the batch's features
        labels: the batch's labels
        navigation: the batch's navigation conditioning
        loss_weights: the weight of every loss by name
        channels_last: convert the features and labels to channels-last first

    Returns:
        the weighted total loss, the unweighted losses by name and the predictions
    """
    if channels_last:
        features = features.apply(to_channels_last)
        labels = labels.apply(to_channels_last)
    predictions = policy.forward(features, navigation)
    losses: dict[str, Tensor] = cast(AnyPolicy, policy).compute_loss(labels, predictions)
    total_loss = torch.zeros((), device=next(iter(losses.values())).device)
    for name, value in losses.items():
        total_loss = total_loss + loss_weights[name] * value.float().reshape(())
    return total_loss, losses, predictions


def _flat_grad_buffer(policy: AnyPolicy | OptimizedModule) -> Tensor:
    """
    Make one zeroed buffer holding every trainable parameter's gradient, setting each .grad to a view into it.

    A frozen parameter loses the gradient it may hold from before it was frozen, which an optimizer would keep applying.

    Args:
        policy: the policy whose gradients the buffer holds

    Returns:
        the flat gradient buffer
    """
    for parameter in policy.parameters():
        if not parameter.requires_grad:
            parameter.grad = None
    parameters = [parameter for parameter in policy.parameters() if parameter.requires_grad]
    dtypes = {parameter.dtype for parameter in parameters}
    assert len(dtypes) == 1, f"one gradient buffer needs one parameter dtype, got {dtypes}"
    flat = torch.zeros(
        sum(parameter.numel() for parameter in parameters),
        dtype=dtypes.pop(),
        device=parameters[0].device,
    )
    offset = 0
    for parameter in parameters:
        # The same strides as the parameter, so autograd accumulates into the view in place.
        parameter.grad = flat[offset : offset + parameter.numel()].as_strided(parameter.shape, parameter.stride())
        offset += parameter.numel()
    return flat


def _assert_grads_alias(policy: AnyPolicy | OptimizedModule, flat: Tensor) -> None:
    """
    Check that every trainable parameter's gradient is still a view into the flat buffer.

    Args:
        policy: the policy to check
        flat: the policy's flat gradient buffer
    """
    for name, parameter in policy.named_parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None, f"{name} has no gradient"
            assert parameter.grad.untyped_storage().data_ptr() == flat.untyped_storage().data_ptr(), (
                f"autograd replaced the gradient view of {name}"
            )


def _copy_gradients(
    gradient_views: Sequence[tuple[Tensor, Tensor]],
    zero_missing: bool,
    accumulate: bool = False,
) -> None:
    """
    Copy the gradients autograd handed over into their views of the flat buffer with one batched copy.

    Args:
        gradient_views: each parameter with its gradient view into the flat buffer
        zero_missing: zero the views of the parameters that got no gradient, for a buffer not zeroed before the step
        accumulate: add the gradients to the views instead, for every micro-batch after a seed's first
    """
    produced = [(view, parameter.grad) for parameter, view in gradient_views if parameter.grad is not None]
    views, gradients = [view for view, _ in produced], [gradient for _, gradient in produced]
    if accumulate:
        torch._foreach_add_(views, gradients)  # pyright: ignore[reportPrivateUsage, reportPrivateImportUsage]
    else:
        torch._foreach_copy_(views, gradients)  # pyright: ignore[reportPrivateUsage, reportPrivateImportUsage]
        missing = [view for parameter, view in gradient_views if parameter.grad is None]
        if zero_missing and missing:
            torch._foreach_zero_(missing)  # pyright: ignore[reportPrivateUsage, reportPrivateImportUsage]
    for parameter, view in gradient_views:
        parameter.grad = view


def _trainable_gradient_ranges(policy: torch.nn.Module, flat: Tensor) -> list[tuple[int, int]] | None:
    """
    Find the parts of a flat gradient buffer that trainable parameters write.

    Args:
        policy: the policy whose gradient views lie in the buffer
        flat: the policy's flat gradient buffer

    Returns:
        the element ranges of the runs of neighbouring trainable parameters, each from its first parameter's start to
        its last one's end, so the alignment gaps inside a run belong to it; None when no frozen parameter has a view
        in the buffer, so the whole buffer is trainable
    """
    views = sorted(
        (int(parameter.grad.storage_offset() - flat.storage_offset()), parameter.numel(), parameter.requires_grad)
        for parameter in policy.parameters()
        if parameter.grad is not None
        and parameter.grad.untyped_storage().data_ptr() == flat.untyped_storage().data_ptr()
    )
    if all(trainable for _, _, trainable in views):
        return None
    ranges: list[tuple[int, int]] = []
    in_run = False
    for start, numel, trainable in views:
        if trainable and in_run:
            ranges[-1] = (ranges[-1][0], start + numel)
        elif trainable:
            ranges.append((start, start + numel))
        in_run = trainable
    return ranges


def _all_reduce_mean(
    flat: Tensor,
    world_size: int,
    reduce_buffer: Tensor | None,
    ranges: Sequence[tuple[int, int]] | None,
) -> None:
    """
    Average a gradient buffer across ranks in place, DDP's way: divide, then sum.

    Args:
        flat: the gradient buffer
        world_size: the number of ranks
        reduce_buffer: a buffer of flat's size to sum in, e.g. in bfloat16 to halve the bytes; None sums flat itself
        ranges: the element ranges to average, each with a collective of its own; None averages the whole buffer. The
            rest, zeros on every rank, is neither sent nor touched.
    """
    parts = (
        [(flat, reduce_buffer)]
        if ranges is None
        else [(flat[start:end], None if reduce_buffer is None else reduce_buffer[start:end]) for start, end in ranges]
    )
    for gradients, reduced in parts:
        gradients.div_(world_size)
        if reduced is None:
            dist.all_reduce(gradients)  # pyright: ignore[reportUnknownMemberType]
            continue
        reduced.copy_(gradients)
        dist.all_reduce(reduced)  # pyright: ignore[reportUnknownMemberType]
        gradients.copy_(reduced)


def _static_copy(tensor: Tensor) -> Tensor:
    """
    Copy a tensor into a new buffer the graph can record on.

    Args:
        tensor: the tensor to copy

    Returns:
        the detached copy
    """
    return tensor.detach().clone()


def split_micro_batches(inputs: SeedInputs, micro_batches: int) -> list[SeedInputs]:
    """
    Split one seed's inputs into equal micro-batches along the batch dimension, as views of the same buffers.

    Args:
        inputs: the seed's features, labels and navigation, every tensor with the batch as its first dimension
        micro_batches: the number of micro-batches

    Returns:
        the micro-batches in row order; the inputs themselves for one micro-batch
    """
    if micro_batches == 1:
        return [inputs]
    batch_sizes = {name: tensor.shape[0] for bundle in inputs for name, tensor in bundle.named_tensors()}
    assert len(set(batch_sizes.values())) == 1, f"the inputs' first dimensions differ: {batch_sizes}"
    batch_size = next(iter(batch_sizes.values()))
    assert batch_size % micro_batches == 0, f"a batch of {batch_size} does not split into {micro_batches} micro-batches"
    size = batch_size // micro_batches
    split: list[SeedInputs] = []
    for start in range(0, batch_size, size):
        features, labels, navigation = inputs
        split.append(
            (
                features.apply(lambda tensor, start=start: tensor[start : start + size]),
                labels.apply(lambda tensor, start=start: tensor[start : start + size]),
                navigation.apply(lambda tensor, start=start: tensor[start : start + size]),
            ),
        )
    return split


def _concatenated(predictions: Sequence[AbstractPredictions]) -> AbstractPredictions:
    """
    Join the micro-batches' predictions along the batch dimension.

    Args:
        predictions: every micro-batch's predictions, in row order

    Returns:
        the predictions of the whole batch
    """
    columns = zip(*([tensor for _, tensor in bundle.named_tensors()] for bundle in predictions), strict=True)
    # apply visits the tensors in named_tensors' order.
    joined = iter([torch.cat(column) for column in columns])
    return predictions[0].apply(lambda _: next(joined))


class CapturedSeedsStep:
    """
    One CUDA graph running every seed's forward, loss, backward, gradient all-reduce and optional update.

    The seeds run concurrently, each on its own stream, which fills a GPU that one small model leaves idle; or in
    series on one stream, so the GPU holds one seed's activations at a time, for a model that fills it alone. A seed's
    batch may run as several micro-batches whose gradients accumulate before the all-reduce and the update, so only one
    micro-batch's activations are alive. The static inputs are copied in before every replay and the static outputs
    read after it.
    """

    def __init__(
        self,
        policies: Sequence[AnyPolicy | OptimizedModule],
        loss_weights: Mapping[str, Tensor],
        channels_last: bool,
        flat_grads: Sequence[Tensor] | None = None,
        seed_updates: Sequence[Callable[[], None]] | None = None,
        copy_gradients: bool = False,
        skip_gradient_zeroing: bool = False,
        reduce_dtype: torch.dtype | None = None,
        stagger_seeds: bool = False,
        serial_seeds: bool = False,
        micro_batches: int = 1,
    ) -> None:
        """
        Initialize the step's static state; the graph is recorded by capture.

        Args:
            policies: one policy per seed, on the device.
            loss_weights: the weight of every loss, as tensors the recording reads.
            channels_last: convert the features and labels to channels-last before the forward.
            flat_grads: every policy's gradient buffer, its parameters' .grad views into it; None builds them.
            seed_updates: per seed, its optimizer update to record after its backward and all-reduce; None records none.
            copy_gradients: copy the gradients into the flat buffer with one batched copy, not one kernel per parameter.
            skip_gradient_zeroing: with copy_gradients, zero only the views of the parameters without a gradient instead
                of the whole buffer; the rest of the buffer (alignment gaps) must stay zero.
            reduce_dtype: all-reduce a copy of each gradient buffer in this dtype and copy the sum back; None
                all-reduces the buffer itself.
            stagger_seeds: start each seed once the seed before finished its forward, so each seed's all-reduce
                overlaps the later seeds' compute.
            serial_seeds: run the seeds one after another on one stream, so each seed reuses the memory of the one
                before; false runs them concurrently on a stream each.
            micro_batches: split every seed's batch into this many equal micro-batches and accumulate their gradients
                before the all-reduce and the update.
        """
        assert not (serial_seeds and stagger_seeds), "stagger_seeds overlaps concurrent seeds; serial_seeds has none"
        self._policies = list(policies)
        self._loss_weights = loss_weights
        self._channels_last = channels_last
        self._seed_updates = list(seed_updates) if seed_updates is not None else None
        self._world_size = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
        self._flat_grads = (
            list(flat_grads) if flat_grads is not None else [_flat_grad_buffer(policy) for policy in self._policies]
        )
        self._stagger_seeds = stagger_seeds
        self._serial_seeds = serial_seeds
        self._micro_batches = micro_batches
        # Per seed, the parts of its gradient buffer that are all-reduced: frozen parameters' zeros are not sent.
        self._reduce_ranges = [
            _trainable_gradient_ranges(policy, flat)
            for policy, flat in zip(self._policies, self._flat_grads, strict=True)
        ]
        self._reduce_buffers = (
            [torch.empty_like(flat, dtype=reduce_dtype) for flat in self._flat_grads]
            if self._world_size > 1 and reduce_dtype is not None
            else None
        )
        self._gradient_views: list[list[tuple[Tensor, Tensor]]] | None = None
        self._skip_gradient_zeroing = copy_gradients and skip_gradient_zeroing
        if copy_gradients:
            for policy, flat in zip(self._policies, self._flat_grads, strict=True):
                _assert_grads_alias(policy, flat)
            self._gradient_views = [
                [
                    (parameter, parameter.grad)
                    for parameter in policy.parameters()
                    if parameter.requires_grad and parameter.grad is not None
                ]
                for policy in self._policies
            ]
        self._streams = [torch.cuda.Stream() for _ in self._policies]
        self._graph = torch.cuda.CUDAGraph()
        self._inputs: list[SeedInputs] = []
        # Per seed, its micro-batches: views into its static inputs.
        self._micro_inputs: list[list[SeedInputs]] = []
        self.totals: list[Tensor] = []
        self.losses: list[dict[str, Tensor]] = []
        self.predictions: list[AbstractPredictions] = []

    @property
    def labels(self) -> list[AbstractLabels]:
        """Every seed's static labels, the ones its static predictions belong to."""
        return [labels for _, labels, _ in self._inputs]

    def capture(self, inputs: Sequence[SeedInputs]) -> None:
        """
        Record the graph on static copies of the inputs, after eager warm-up passes whose BatchNorm updates are undone.

        The gradient buffers are zeroed first: what no trainable parameter writes, the alignment gaps and the views of
        frozen parameters, must hold zeros for the clipping norm and the all-reduce.

        Args:
            inputs: one seed's features, labels and navigation per seed
        """
        for flat in self._flat_grads:
            flat.zero_()
        self._inputs = [
            (features.apply(_static_copy), labels.apply(_static_copy), navigation.apply(_static_copy))
            for features, labels, navigation in inputs
        ]
        self._micro_inputs = [split_micro_batches(seed_inputs, self._micro_batches) for seed_inputs in self._inputs]
        saved_buffers = [{name: buffer.clone() for name, buffer in policy.named_buffers()} for policy in self._policies]
        self._check_gradient_coverage()
        side_stream = torch.cuda.Stream()
        side_stream.wait_stream(torch.cuda.current_stream())  # pyright: ignore[reportUnknownMemberType]
        with torch.cuda.stream(side_stream):
            for _ in range(_WARMUP_PASSES):
                self._run(with_updates=False)
        torch.cuda.current_stream().wait_stream(side_stream)  # pyright: ignore[reportUnknownMemberType]
        torch.cuda.synchronize()
        # The recording allocates from a pool of its own, so the warm-up's cached blocks would only sit beside it.
        torch.cuda.empty_cache()
        for policy, buffers in zip(self._policies, saved_buffers, strict=True):
            for name, buffer in policy.named_buffers():
                buffer.copy_(buffers[name])
        for policy, flat in zip(self._policies, self._flat_grads, strict=True):
            _assert_grads_alias(policy, flat)
        # thread_local: the loader's pin-memory thread keeps making CUDA calls while this thread records.
        with torch.cuda.graph(self._graph, stream=side_stream, capture_error_mode="thread_local"):
            self._run(with_updates=True)
        LOG.info(
            f"Recorded the {len(self._policies)} seeds' step into one CUDA graph, "
            f"{'in series' if self._serial_seeds else 'concurrent'}, {self._micro_batches} micro-batches per seed",
        )

    def _check_gradient_coverage(self) -> None:
        """
        Raise if a trainable parameter gets no gradient from the step: the flat optimizer would still decay it every step.
        """
        for policy, micro_inputs in zip(self._policies, self._micro_inputs, strict=True):
            features, labels, navigation = micro_inputs[0]
            parameters = {name: parameter for name, parameter in policy.named_parameters() if parameter.requires_grad}
            gradient_views = {name: parameter.grad for name, parameter in parameters.items()}
            for parameter in parameters.values():
                parameter.grad = None
            total_loss, _, _ = policy_forward_and_loss(
                policy,
                features,
                labels,
                navigation,
                self._loss_weights,
                self._channels_last,
            )
            total_loss.backward()  # pyright: ignore[reportUnknownMemberType]
            missing = sorted(name for name, parameter in parameters.items() if parameter.grad is None)
            for name, parameter in parameters.items():
                parameter.grad = gradient_views[name]
            if missing:
                raise ValueError(
                    f"{len(missing)} trainable parameters get no gradient from the step, e.g. {missing[:5]}; "
                    "freeze them with requires_grad=False or use them, since the flat optimizer decays them every step",
                )

    def _run(self, with_updates: bool) -> None:
        """
        Run every seed's step, each on its own stream or all in series on the current one.

        Args:
            with_updates: also run the optimizer updates, which the warm-up passes skip
        """
        current_stream = torch.cuda.current_stream()
        self.totals, self.losses, self.predictions = [], [], []
        forward_done: torch.cuda.Event | None = None
        for seed_index, (policy, stream, flat, micro_inputs) in enumerate(
            zip(
                self._policies,
                self._streams,
                self._flat_grads,
                self._micro_inputs,
                strict=True,
            ),
        ):
            if not self._serial_seeds:
                stream.wait_stream(current_stream)  # pyright: ignore[reportUnknownMemberType]
                if forward_done is not None:
                    stream.wait_event(forward_done)  # pyright: ignore[reportUnknownMemberType, reportArgumentType]
            with contextlib.nullcontext() if self._serial_seeds else torch.cuda.stream(stream):
                if not self._skip_gradient_zeroing:
                    flat.zero_()
                micro_totals: list[Tensor] = []
                micro_losses: list[dict[str, Tensor]] = []
                micro_predictions: list[AbstractPredictions] = []
                for micro_index, (features, labels, navigation) in enumerate(micro_inputs):
                    if self._gradient_views is not None:
                        for parameter, _ in self._gradient_views[seed_index]:
                            parameter.grad = None
                    total_loss, losses, predictions = policy_forward_and_loss(
                        policy,
                        features,
                        labels,
                        navigation,
                        self._loss_weights,
                        self._channels_last,
                    )
                    if self._stagger_seeds and micro_index == len(micro_inputs) - 1:
                        forward_done = torch.cuda.Event()
                        forward_done.record(stream)  # pyright: ignore[reportUnknownMemberType]
                    total_loss.backward()  # pyright: ignore[reportUnknownMemberType]
                    if self._gradient_views is not None:
                        _copy_gradients(
                            self._gradient_views[seed_index],
                            self._skip_gradient_zeroing,
                            accumulate=micro_index > 0,
                        )
                    micro_totals.append(total_loss.detach())
                    micro_losses.append({name: value.detach() for name, value in losses.items()})
                    micro_predictions.append(predictions.apply(Tensor.detach))
                    # The autograd graph holds the micro-batch's activations until its last reference goes.
                    del total_loss, losses, predictions
                if len(micro_inputs) > 1:
                    # The mean of the micro-batches' gradients, as one batch of all their rows would give.
                    flat.div_(len(micro_inputs))
                if self._world_size > 1:
                    reduce_buffer = None if self._reduce_buffers is None else self._reduce_buffers[seed_index]
                    _all_reduce_mean(flat, self._world_size, reduce_buffer, self._reduce_ranges[seed_index])
                if with_updates and self._seed_updates is not None:
                    self._seed_updates[seed_index]()
                if len(micro_inputs) == 1:
                    self.totals.append(micro_totals[0])
                    self.losses.append(micro_losses[0])
                    self.predictions.append(micro_predictions[0])
                else:
                    self.totals.append(torch.stack(micro_totals).mean())
                    self.losses.append(
                        {
                            name: torch.stack([losses[name] for losses in micro_losses]).mean()
                            for name in micro_losses[0]
                        },
                    )
                    self.predictions.append(_concatenated(micro_predictions))
        if not self._serial_seeds:
            for stream in self._streams:
                current_stream.wait_stream(stream)  # pyright: ignore[reportUnknownMemberType]

    def copy_inputs(
        self,
        seed_index: int,
        features: AbstractFeatures,
        labels: AbstractLabels,
        navigation: NavigationConditioning,
    ) -> None:
        """
        Copy one seed's inputs of this step into its static buffers; names and shapes must match the recording.

        Args:
            seed_index: the seed whose inputs these are
            features: the seed's features
            labels: the seed's labels
            navigation: the seed's navigation conditioning
        """
        static_tensors: list[Tensor] = []
        tensors: list[Tensor] = []
        for static_bundle, bundle in zip(self._inputs[seed_index], (features, labels, navigation), strict=True):
            static_by_name = dict(static_bundle.named_tensors())
            by_name = dict(bundle.named_tensors())
            assert static_by_name.keys() == by_name.keys(), (
                f"the batch's tensors {sorted(by_name)} differ from the recorded ones {sorted(static_by_name)}"
            )
            for name, tensor in by_name.items():
                static_tensor = static_by_name[name]
                assert static_tensor.shape == tensor.shape, (
                    f"{name}: recorded {tuple(static_tensor.shape)}, got {tuple(tensor.shape)}"
                )
                assert static_tensor.dtype == tensor.dtype, (
                    f"{name}: recorded {static_tensor.dtype}, got {tensor.dtype}"
                )
                static_tensors.append(static_tensor)
                tensors.append(tensor)
        torch._foreach_copy_(static_tensors, tensors)  # pyright: ignore[reportPrivateImportUsage]

    def replay(self) -> None:
        """Run the recorded step on the current static inputs."""
        self._graph.replay()
