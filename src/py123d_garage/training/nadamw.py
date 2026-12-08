# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""
NAdamW (AdamW with Nesterov's look-ahead, or plain AdamW) with gradient-norm clipping over flat parameter, gradient
and moment buffers, one update per param group.
"""

from __future__ import annotations

import contextlib
import functools
import math
from collections.abc import Callable, Sequence
from typing import Any, cast

import torch
from torch import Tensor
from typing_extensions import override

from py123d_garage.common.kernelizable import kernelizable

# Inductor's compiled graphs read the parameters with vectorized loads, so every parameter starts on a 256-byte boundary.
_ALIGNMENT_BYTES = 256
# clip_grad_norm_'s guard against a zero norm.
_NORM_EPS = 1e-6


def _aligned_offsets(parameters: Sequence[Tensor]) -> tuple[list[int], int]:
    """
    Lay out parameters in one flat buffer with each starting on an aligned boundary.

    Args:
        parameters: the parameters to lay out, in order

    Returns:
        each parameter's element offset and the buffer's total size in elements
    """
    offsets: list[int] = []
    offset = 0
    for parameter in parameters:
        offsets.append(offset)
        offset += _aligned_numel(parameter)
    return offsets, offset


def _aligned_numel(parameter: Tensor) -> int:
    """
    Count the elements a parameter takes in a flat buffer, up to the next aligned boundary.

    Args:
        parameter: the parameter

    Returns:
        its elements, rounded up to the alignment
    """
    alignment = _ALIGNMENT_BYTES // parameter.element_size()
    return -(-parameter.numel() // alignment) * alignment


@kernelizable
def clip_adamw_update(
    params: Tensor,
    grads: Tensor,
    exp_avg: Tensor,
    exp_avg_sq: Tensor,
    scale: Tensor,
    hyperparameters: Tensor,
    beta1: float,
    beta2: float,
    eps: float,
    weight_decay: float,
    nesterov: bool = False,
) -> None:
    """
    Apply the clip scale, the AdamW moments, the weight decay and the update to one param group's flat buffers in place.

    A scale of 0 skips the step: the parameters and both moments keep their values, whatever the gradients hold.

    Args:
        params: the group's parameters, flat
        grads: their gradients, flat
        exp_avg: the first moments, flat
        exp_avg_sq: the second moments, flat
        scale: the model's clip scale, a scalar on the device; 0 skips the step
        hyperparameters: the group's learning rate, step size and root of the second-moment bias correction, on the
            device, so a recorded launch replays with the current schedule
        beta1: the first moment's decay
        beta2: the second moment's decay
        eps: the term added to the denominator
        weight_decay: the decoupled weight decay
        nesterov: NAdamW as AlgoPerf's baseline runs it: the update takes the first moment one step ahead,
            beta1 * exp_avg + (1 - beta1) * grad, with the same bias correction
    """
    lr: Tensor = hyperparameters[0]
    step_size: Tensor = hyperparameters[1]
    bias2_sqrt: Tensor = hyperparameters[2]
    skip: Tensor = scale == 0
    # Selected, not multiplied: a non-finite gradient times 0 is still not finite.
    scaled_grads: Tensor = torch.where(skip, 0.0, grads * scale)
    new_exp_avg: Tensor = exp_avg * beta1 + scaled_grads * (1.0 - beta1)
    new_exp_avg_sq: Tensor = exp_avg_sq * beta2 + scaled_grads * scaled_grads * (1.0 - beta2)
    denominator: Tensor = new_exp_avg_sq.sqrt() / bias2_sqrt + eps
    numerator: Tensor = torch.lerp(scaled_grads, new_exp_avg, beta1) if nesterov else new_exp_avg
    update: Tensor = step_size * numerator / denominator
    decay: Tensor = (lr * weight_decay).neg().add_(1.0)
    params.copy_(torch.where(skip, params, params * decay - update))
    exp_avg.copy_(torch.where(skip, exp_avg, new_exp_avg))
    exp_avg_sq.copy_(torch.where(skip, exp_avg_sq, new_exp_avg_sq))


class NAdamW(torch.optim.Optimizer):
    """
    NAdamW, or plain AdamW without nesterov, with gradient-norm clipping over flat parameter, gradient and moment
    buffers, one update per param group.

    Parameters and gradients become views into one buffer per model, and torch's LR schedulers still apply.

    The updates cover the parameters that require a gradient; a parameter frozen later keeps its place in the buffers
    and is left as it is, with no step, no weight decay and no pull, once select_trainable_parameters has run.
    """

    def __init__(
        self,
        model_param_groups: Sequence[Sequence[dict[str, Any]]],
        lr: float,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        max_grad_norm: float | None = None,
        gradient_pool: torch.cuda.MemPool | None = None,
        ema_decays: Sequence[float] = (),
        nesterov: bool = True,
    ) -> None:
        """
        Initializes the optimizer and moves the parameters into the flat buffers.

        Args:
            model_param_groups: per model, its param groups (params and weight_decay) as torch.optim.AdamW takes them.
                A group's start_decay pulls its parameters toward the values they have now, by that share of the
                distance per step and unit of the group's learning rate.
            lr: learning rate; the schedulers move it per group.
            betas: running-average factors of the gradient and of its square.
            eps: added to the root of the second moment.
            max_grad_norm: every model's gradient is scaled to at most this norm before the update; None clips nothing.
            gradient_pool: the memory pool the gradient buffers are allocated from; None uses the caching allocator.
            ema_decays: decays per step of exponential moving averages of every model's parameters, one more buffer
                per model and decay; empty keeps no average.
            nesterov: the update along the first moment one step ahead, NAdamW; false is plain AdamW. See
                clip_adamw_update.
        """
        groups: list[dict[str, Any]] = [
            {**group, "model": model_index}
            for model_index, groups_of_model in enumerate(model_param_groups)
            for group in groups_of_model
        ]
        super().__init__(groups, {"lr": lr, "betas": betas, "eps": eps, "weight_decay": 0.0, "start_decay": 0.0})
        self._max_grad_norm = max_grad_norm
        self._nesterov = nesterov
        self._ema_decays = list(ema_decays)
        self._num_steps = 0
        self._graphed = False
        self._flat_params: list[Tensor] = []
        self._flat_grads: list[Tensor] = []
        self._exp_avgs: list[Tensor] = []
        self._exp_avg_sqs: list[Tensor] = []
        # Per model, one average buffer per decay.
        self._averages: list[list[Tensor]] = []
        self._first_parameters: list[Tensor] = []
        # Per param group: the model's index and the group's element range in the model's buffers.
        self._group_ranges: list[tuple[int, int, int]] = []
        # Per param group: its element range in the model's second-moment buffer, which holds only the groups that
        # keep a second moment, in group order; None for a group without one.
        self._second_moment_ranges: list[tuple[int, int] | None] = []
        # Per param group, the element ranges of its runs of neighbouring trainable parameters, which the updates
        # cover; see select_trainable_parameters.
        self._trainable_ranges: list[list[tuple[int, int]]] = []
        for model_index in range(len(model_param_groups)):
            groups_of_model = [group for group in self.param_groups if group["model"] == model_index]
            parameters = [cast(Tensor, parameter) for group in groups_of_model for parameter in group["params"]]
            dtypes = {parameter.dtype for parameter in parameters}
            assert len(dtypes) == 1, f"one buffer per model needs one parameter dtype, got {dtypes}"
            offsets, total = _aligned_offsets(parameters)
            flat_params = torch.zeros(total, dtype=dtypes.pop(), device=parameters[0].device)
            with contextlib.nullcontext() if gradient_pool is None else torch.cuda.use_mem_pool(gradient_pool):
                flat_grads = torch.zeros_like(flat_params)
            for parameter, offset in zip(parameters, offsets, strict=True):
                view = flat_params[offset : offset + parameter.numel()].as_strided(parameter.shape, parameter.stride())
                view.copy_(parameter.detach())
                parameter.data = view
                parameter.grad = flat_grads[offset : offset + parameter.numel()].as_strided(
                    parameter.shape,
                    parameter.stride(),
                )
            start = 0
            second_moment_size = 0
            for group in groups_of_model:
                size = _aligned_offsets([cast(Tensor, parameter) for parameter in group["params"]])[1]
                self._group_ranges.append((model_index, start, start + size))
                start += size
                if self._keeps_second_moment(group):
                    self._second_moment_ranges.append((second_moment_size, second_moment_size + size))
                    second_moment_size += size
                else:
                    self._second_moment_ranges.append(None)
            self._flat_params.append(flat_params)
            self._flat_grads.append(flat_grads)
            self._exp_avgs.append(torch.zeros_like(flat_params))
            self._exp_avg_sqs.append(flat_params.new_zeros(second_moment_size))
            self._averages.append([flat_params.clone() for _ in self._ema_decays])
            self._first_parameters.append(parameters[0])
        # Per group with a start_decay, a copy of its range of the model's parameter buffer.
        self._starts: dict[int, Tensor] = {
            group_index: self._flat_params[model_index][start:end].clone()
            for group_index, (model_index, start, end) in enumerate(self._group_ranges)
            if self.param_groups[group_index]["start_decay"]
        }
        # Per group: learning rate, step size and root of the second-moment bias correction.
        self._hyperparameters = torch.zeros(len(self.param_groups), 3, device=self._flat_params[0].device)
        device = self._flat_params[0].device
        # Per model, on the device so a recorded step updates them: 1 when this step's gradient norm is finite and the
        # step applies, 0 when it is skipped; and the steps skipped so far.
        self._step_applies = torch.ones(len(self._flat_params), device=device)
        self._skipped_steps = torch.zeros(len(self._flat_params), device=device)
        self._select_trainable_ranges()

    def select_trainable_parameters(self) -> None:
        """
        Make the updates cover the parameters that require a gradient now; call it after freezing or unfreezing some.

        A frozen parameter's gradient view must hold zeros from then on, as the clipping norm reads the whole buffer.
        """
        self._select_trainable_ranges()

    def _select_trainable_ranges(self) -> None:
        """Find every param group's runs of neighbouring trainable parameters in its model's buffers."""
        self._trainable_ranges = []
        for group in self.param_groups:
            ranges: list[tuple[int, int]] = []
            for parameter in cast(list[Tensor], group["params"]):
                if not parameter.requires_grad:
                    continue
                start = self._locate(parameter)[1]
                end = start + _aligned_numel(parameter)
                if ranges and ranges[-1][1] == start:
                    ranges[-1] = (ranges[-1][0], end)
                else:
                    ranges.append((start, end))
            self._trainable_ranges.append(ranges)

    def _keeps_second_moment(self, group: dict[str, Any]) -> bool:
        """
        Tell whether a param group's update reads a second moment; a group without one gets no range in that buffer.

        Called while the buffers are laid out, before a subclass's own state exists.

        Args:
            group: the param group

        Returns:
            True for every group here, as AdamW divides every update by it
        """
        del group
        return True

    @property
    def flat_gradients(self) -> list[Tensor]:
        """Every model's gradient buffer, which its parameters' .grad are views into."""
        return list(self._flat_grads)

    @override
    def zero_grad(self, set_to_none: bool = True) -> None:
        """Zero the gradient buffers, keeping every parameter's .grad a view into them."""
        for flat_grads in self._flat_grads:
            flat_grads.zero_()

    @property
    def skipped_steps(self) -> Tensor:
        """Per model, the steps skipped for a non-finite gradient norm so far, on the device."""
        return self._skipped_steps

    def _clip_scale(self, model_index: int) -> Tensor:
        """
        Compute the factor clip_grad_norm_ would scale one model's gradients by, or 0 to skip a non-finite gradient.

        A gradient norm that is NaN or infinite skips the model's step: its gradients are zeroed, the scale is 0, which
        the update keeps the parameters and moments at, and the model's skip count goes up; all on the device.

        Args:
            model_index: the model whose gradient buffer to read

        Returns:
            the scale as a scalar device tensor the kernel reads
        """
        flat_grads = self._flat_grads[model_index]
        norm = torch.dot(flat_grads, flat_grads).sqrt()
        finite = norm.isfinite()
        flat_grads.masked_fill_(~finite, 0.0)
        applies: Tensor = finite.to(self._step_applies.dtype)
        self._step_applies[model_index].copy_(applies)
        self._skipped_steps[model_index].add_(applies.neg().add_(1.0))
        if self._max_grad_norm is None:
            return applies.to(flat_grads.dtype)
        return torch.where(finite, torch.clamp(self._max_grad_norm / (norm + _NORM_EPS), max=1.0), 0.0)

    def _launch(self, group_index: int, start: int, end: int, scale: Tensor) -> None:
        """
        Launch the update kernel on one range of a param group in its model's buffers.

        Args:
            group_index: the param group the range belongs to
            start: the range's first element in the model's buffers
            end: the element after the range's last
            scale: the model's clip scale
        """
        group = self.param_groups[group_index]
        model_index, group_start, _ = self._group_ranges[group_index]
        beta1, beta2 = cast(tuple[float, float], group["betas"])
        second_moment_range = self._second_moment_ranges[group_index]
        assert second_moment_range is not None, f"param group {group_index} keeps no second moment for AdamW"
        # The range's place in the group's part of the compact second-moment buffer.
        second_moment_start = second_moment_range[0] + start - group_start
        clip_adamw_update(
            self._flat_params[model_index][start:end],
            self._flat_grads[model_index][start:end],
            self._exp_avgs[model_index][start:end],
            self._exp_avg_sqs[model_index][second_moment_start : second_moment_start + end - start],
            scale,
            self._hyperparameters[group_index],
            beta1,
            beta2,
            cast(float, group["eps"]),
            cast(float, group["weight_decay"]),
            nesterov=self._nesterov,
        )

    def _update(self, model_index: int) -> None:
        """
        Clip and update one model's parameters with the loaded hyperparameters.

        Args:
            model_index: the model to update
        """
        scale = self._clip_scale(model_index)
        for group_index, (group_model, _, _) in enumerate(self._group_ranges):
            if group_model == model_index:
                for start, end in self._trainable_ranges[group_index]:
                    self._launch(group_index, start, end, scale)
        self._settle(model_index)

    def _settle(self, model_index: int) -> None:
        """
        Pull the trainable parameters of one model's start_decay groups toward their start values and move its
        parameter averages.

        Args:
            model_index: the model whose update just ran
        """
        flat_params = self._flat_params[model_index]
        for group_index, start_values in self._starts.items():
            group_model, group_start, _ = self._group_ranges[group_index]
            if group_model != model_index:
                continue
            # Read on the device like the kernel's rate; times 0 for a skipped step.
            lr = self._hyperparameters[group_index, 0] * self._step_applies[model_index]
            weight = (lr * cast(float, self.param_groups[group_index]["start_decay"])).to(flat_params.dtype)
            for start, end in self._trainable_ranges[group_index]:
                flat_params[start:end].lerp_(start_values[start - group_start : end - group_start], weight)
        for average, decay in zip(self._averages[model_index], self._ema_decays, strict=True):
            average.lerp_(flat_params, 1.0 - decay)

    def holds(self, parameter: Tensor) -> bool:
        """
        Tell whether a parameter lives in the optimizer's buffers, trainable now or frozen since it was built.

        Args:
            parameter: any parameter

        Returns:
            true for a parameter the optimizer was built with
        """
        return any(
            parameter.untyped_storage().data_ptr() == flat_params.untyped_storage().data_ptr()
            for flat_params in self._flat_params
        )

    def _locate(self, parameter: Tensor) -> tuple[int, int]:
        """
        Find a parameter in the flat buffers.

        Args:
            parameter: a parameter the optimizer holds

        Returns:
            its model's index and its first element in the model's buffers
        """
        (model_index,) = [
            index
            for index, flat_params in enumerate(self._flat_params)
            if parameter.untyped_storage().data_ptr() == flat_params.untyped_storage().data_ptr()
        ]
        return model_index, int(parameter.storage_offset()) - int(self._flat_params[model_index].storage_offset())

    def clear_moments(self, parameters: Sequence[Tensor]) -> None:
        """
        Zero the moments of these parameters in place, so a re-initialized module starts its averages afresh.

        The bias corrections follow the shared step count, so the first updates after a late clear exceed Adam's.

        Args:
            parameters: the parameters whose moments to clear
        """
        for parameter in parameters:
            model_index, start = self._locate(parameter)
            self._exp_avgs[model_index][start : start + parameter.numel()].zero_()
            for (group_model, group_start, group_end), second_moment_range in zip(
                self._group_ranges,
                self._second_moment_ranges,
                strict=True,
            ):
                if group_model == model_index and group_start <= start < group_end and second_moment_range is not None:
                    second_moment_start = second_moment_range[0] + start - group_start
                    self._exp_avg_sqs[model_index][
                        second_moment_start : second_moment_start + parameter.numel()
                    ].zero_()

    def normalized_step_rms(self, parameters: Sequence[Tensor]) -> Tensor | None:
        """
        Measure the size of AdamW's step before the learning rate: the RMS over these parameters of the first moment
        over the root of the second plus eps, both bias-corrected.

        Gradients that are pure noise from step to step give sqrt((1 - beta1) / (1 + beta1)), 0.23 at beta1 0.9;
        gradients that keep their sign give up to 1. Muon's match_rms_adamw sizes its updates for 0.2.

        Args:
            parameters: parameters the optimizer holds

        Returns:
            the RMS, or None before the first step, without parameters, or when one of them keeps no second moment
        """
        if self._num_steps == 0 or not parameters:
            return None
        beta1, beta2 = cast("tuple[float, float]", self.defaults["betas"])
        eps = cast(float, self.defaults["eps"])
        squares: list[Tensor] = []
        count = 0
        for parameter in parameters:
            model_index, start = self._locate(parameter)
            second_moment_start: int | None = None
            for (group_model, group_start, group_end), second_moment_range in zip(
                self._group_ranges,
                self._second_moment_ranges,
                strict=True,
            ):
                if group_model == model_index and group_start <= start < group_end and second_moment_range is not None:
                    second_moment_start = second_moment_range[0] + start - group_start
            if second_moment_start is None:
                return None
            size = parameter.numel()
            first = self._exp_avgs[model_index][start : start + size] / (1.0 - beta1**self._num_steps)
            second = self._exp_avg_sqs[model_index][second_moment_start : second_moment_start + size]
            step = first / ((second / (1.0 - beta2**self._num_steps)).sqrt() + eps)
            squares.append(step.square().sum())
            count += size
        return (torch.stack(squares).sum() / count).sqrt()

    @property
    def ema_decays(self) -> list[float]:
        """The decays of the exponential moving averages the optimizer keeps, in the order of their buffers."""
        return list(self._ema_decays)

    @property
    def has_averages(self) -> bool:
        """Whether the optimizer keeps exponential moving averages of the parameters."""
        return bool(self._ema_decays)

    def averaged_parameter(self, parameter: Tensor, decay_index: int = 0) -> Tensor:
        """
        View one exponential moving average of one parameter.

        Args:
            parameter: a parameter the optimizer holds
            decay_index: which average, by the position of its decay in ema_decays

        Returns:
            its average, a view into the model's average buffer in the parameter's shape
        """
        model_index, start = self._locate(parameter)
        return self._averages[model_index][decay_index][start : start + parameter.numel()].as_strided(
            parameter.shape,
            parameter.stride(),
        )

    def resync_averages(self, parameters: Sequence[Tensor]) -> None:
        """
        Copy these parameters over their averages in place, so a re-initialized module's average restarts from it.

        Args:
            parameters: the parameters whose averages to reset
        """
        for parameter in parameters:
            model_index, start = self._locate(parameter)
            for average in self._averages[model_index]:
                average[start : start + parameter.numel()].copy_(
                    self._flat_params[model_index][start : start + parameter.numel()],
                )

    def resync_starts(self, parameters: Sequence[Tensor]) -> None:
        """
        Copy these parameters over their start values in place, so a re-initialized module is pulled toward its new
        values; parameters outside the start_decay groups have none.

        Args:
            parameters: the parameters whose start values to reset
        """
        for parameter in parameters:
            model_index, offset = self._locate(parameter)
            for group_index, start_values in self._starts.items():
                group_model, start, end = self._group_ranges[group_index]
                if group_model == model_index and start <= offset < end:
                    start_values[offset - start : offset - start + parameter.numel()].copy_(
                        self._flat_params[model_index][offset : offset + parameter.numel()],
                    )

    def load_hyperparameters(self) -> None:
        """Write every group's learning rate and the coming step's bias corrections into the tensor the kernel reads."""
        step = self._num_steps + 1
        rows: list[list[float]] = []
        for group in self.param_groups:
            lr = cast(float, group["lr"])
            beta1, beta2 = cast(tuple[float, float], group["betas"])
            rows.append([lr, lr / (1.0 - beta1**step), math.sqrt(1.0 - beta2**step)])
        values = torch.tensor(rows, dtype=torch.float32)
        # Pinned through the caching host allocator, which frees the block only once the copy is done; a CPU run has
        # nothing to pin.
        if self._hyperparameters.is_cuda:
            values = values.pin_memory()
        self._hyperparameters.copy_(values, non_blocking=True)

    def graph_updates(self) -> list[Callable[[], None]]:
        """
        Hand out each model's clip and update, to record into a CUDA graph right after the model's backward.

        Afterwards load_hyperparameters must run before every replay, and step only counts the steps. A recording
        covers the parameters trainable when it is made (select_trainable_parameters), so it is made again after that
        set changes.

        Returns:
            one update callable per model
        """
        self._graphed = True
        return [functools.partial(self._update, model_index) for model_index in range(len(self._flat_params))]

    # Torch's stubs overload step on the closure; one signature cannot satisfy both overloads.
    @override
    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> float | None:  # pyright: ignore[reportIncompatibleMethodOverride]
        """
        Clip every model's gradient and update each group, or only count the step once graph_updates is recorded.
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for first_parameter, flat_params in zip(self._first_parameters, self._flat_params, strict=True):
            assert first_parameter.untyped_storage().data_ptr() == flat_params.untyped_storage().data_ptr(), (
                "the parameters left their flat buffer; build NAdamW after moving the model"
            )
        if not self._graphed:
            self.load_hyperparameters()
            for model_index in range(len(self._flat_params)):
                self._update(model_index)
        self._num_steps += 1
        return loss

    @override
    def state_dict(self) -> dict[str, Any]:
        """
        Save the moments, averages and decays per model and the start values per group on the CPU, the step count and
        the groups' settings.
        """
        return {
            "state": {
                "num_steps": self._num_steps,
                "exp_avgs": [exp_avg.to("cpu", copy=True) for exp_avg in self._exp_avgs],
                "exp_avg_sqs": [exp_avg_sq.to("cpu", copy=True) for exp_avg_sq in self._exp_avg_sqs],
                "averages": [[average.to("cpu", copy=True) for average in averages] for averages in self._averages],
                "ema_decays": list(self._ema_decays),
                "skipped_steps": self._skipped_steps.to("cpu", copy=True),
                "starts": {group_index: start.to("cpu", copy=True) for group_index, start in self._starts.items()},
            },
            "param_groups": [
                {key: value for key, value in group.items() if key != "params"} for group in self.param_groups
            ],
        }

    @override
    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """
        Copy the moments, the averages of matching decays and the start values into the buffers, restore the groups'
        settings.
        """
        state = cast(dict[str, Any], state_dict["state"])
        self._num_steps = cast(int, state["num_steps"])
        for exp_avg, saved in zip(self._exp_avgs, cast(list[Tensor], state["exp_avgs"]), strict=True):
            exp_avg.copy_(saved)
        saved_exp_avg_sqs = cast(list[Tensor], state["exp_avg_sqs"])
        for model_index, (exp_avg_sq, saved) in enumerate(zip(self._exp_avg_sqs, saved_exp_avg_sqs, strict=True)):
            if saved.numel() == exp_avg_sq.numel():
                exp_avg_sq.copy_(saved)
                continue
            # A checkpoint from before the buffer dropped the groups without a second moment: one value per parameter.
            assert saved.numel() == self._flat_params[model_index].numel(), (
                f"the checkpoint's second moment has {saved.numel()} elements, the optimizer's {exp_avg_sq.numel()}"
            )
            for (group_model, start, end), second_moment_range in zip(
                self._group_ranges,
                self._second_moment_ranges,
                strict=True,
            ):
                if group_model == model_index and second_moment_range is not None:
                    exp_avg_sq[slice(*second_moment_range)].copy_(saved[start:end])
        # Averages of decays the checkpoint lacks stay at the loaded parameters; a checkpoint without the decays
        # saved its averages in the current order.
        saved_averages = cast(list[list[Tensor]], state.get("averages", [[] for _ in self._averages]))
        saved_decays = cast(list[float], state.get("ema_decays", self._ema_decays))
        for averages, saved in zip(self._averages, saved_averages, strict=True):
            saved_by_decay = dict(zip(saved_decays[: len(saved)], saved, strict=True))
            for average, decay in zip(averages, self._ema_decays, strict=True):
                if decay in saved_by_decay:
                    average.copy_(saved_by_decay[decay])
        # A checkpoint from before the skip count starts it at 0.
        if "skipped_steps" in state:
            self._skipped_steps.copy_(cast(Tensor, state["skipped_steps"]))
        # Start values the checkpoint lacks stay at the loaded parameters.
        for group_index, saved_start in cast(dict[int, Tensor], state.get("starts", {})).items():
            self._starts[group_index].copy_(saved_start)
        saved_groups = cast(list[dict[str, Any]], state_dict["param_groups"])
        for group, saved_group in zip(self.param_groups, saved_groups, strict=True):
            group.update({key: value for key, value in saved_group.items() if key != "params"})
