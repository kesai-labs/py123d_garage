# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""
The kernels of this package, each a faster implementation of one kernelizable function of py123d_garage, and the
dispatch that runs a kernel where it supports a call and native torch everywhere else.

A kernel never ends a run: a call it declines, an exception it raises, a check it fails or a build the GPU cannot run
all fall back to the native function, and the report says where and why.
"""

from __future__ import annotations

import copy
import hashlib
import inspect
import json
import logging
import time
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from py123d_garage.common.kernelizable import KERNELIZABLES, Kernelizable

LOG = logging.getLogger(__name__)

_PACKAGE_DIR = Path(__file__).parent
# The kernels of a family that does not import are never registered; the package's __init__ fills this.
FAILED_FAMILIES: dict[str, str] = {}
try:
    from py123d_garage_extensions._build import ARCHITECTURES as BUILT_ARCHITECTURES
except ImportError:
    BUILT_ARCHITECTURES: tuple[str, ...] = ()

# What supports() may return: True, or False or the reason the kernel declines the call.
Support = bool | str
# Rounding tolerance of the check against native torch: bf16's eps times this, of the native output's magnitude.
# Only for calls without a float64 reference.
_CHECK_EPS_FACTOR = 16.0
_BF16_EPS = 2.0**-8
# With a float64 reference, a kernel output or input gradient fails when its error against the reference exceeds
# this factor times native torch's own error there plus this many epsilons of its dtype: a kernel may round like
# native torch, never be worse than twice its error.
_NATIVE_ERROR_FACTOR = 2.0
_DTYPE_EPS_FACTOR = 2.0
# Seed of the output gradient the check sends back through the kernel, native torch and the reference.
_COTANGENT_SEED = 1234


@dataclass
class Kernel:
    """One kernel: its target, its implementation, when it applies, and what happened to it in this run."""

    target: Kernelizable[Any, Any]
    implementation: Callable[..., Any]
    supports: Callable[..., Support]
    name: str
    # In-place kernels change their arguments; the check compares the changed arguments against copies native torch
    # and the float64 reference changed.
    inplace: bool
    # Builds one call (positional and keyword arguments) the check runs when the checked step never calls the kernel's
    # function, e.g. the optimizer update outside the forward and backward; None for none or where it cannot run.
    example: Callable[[], tuple[tuple[Any, ...], dict[str, Any]] | None] | None = None
    # For a kernel whose correct outputs are not unique, e.g. indices among ties: called with the kernel's output,
    # native torch's and the call's arguments, it returns None where both are right or what differs. It replaces the
    # comparison against the float64 reference and the gradient check.
    same_result: Callable[..., str | None] | None = None
    # candidate until the check ran; then active, unused (never called in the check), skipped (declined every call)
    # or failed (an exception or a mismatch), after which it never runs again in this run.
    state: str = "candidate"
    reason: str = ""
    calls: int = 0
    kernel_calls: int = 0
    fallbacks: Counter[str] = field(default_factory=Counter)
    # Kernel calls the check let through without a comparison, by reason.
    unchecked: Counter[str] = field(default_factory=Counter)
    # Largest error against the float64 reference (or against native torch without one), of the outputs and of the
    # input gradients, and native torch's own error against the reference at the same calls.
    max_error: float = 0.0
    max_native_error: float = 0.0
    max_gradient_error: float = 0.0
    max_native_gradient_error: float = 0.0
    gradient_checks: int = 0
    shapes: set[str] = field(default_factory=set)

    def report(self) -> dict[str, Any]:
        """
        The kernel's row of the report.

        Returns:
            its state, counts, fallback reasons, check error and call shapes.
        """
        return {
            "kernel": self.name,
            "target": repr(self.target),
            "state": self.state,
            "reason": self.reason,
            "calls": self.calls,
            "kernel_calls": self.kernel_calls,
            "fallbacks": dict(self.fallbacks),
            "unchecked": dict(self.unchecked),
            "max_relative_error": self.max_error,
            "max_native_relative_error": self.max_native_error,
            "max_gradient_relative_error": self.max_gradient_error,
            "max_native_gradient_relative_error": self.max_native_gradient_error,
            "gradient_checks": self.gradient_checks,
            "shapes": sorted(self.shapes),
        }


KERNELS: list[Kernel] = []


def kernel(
    target: Kernelizable[Any, Any],
    *,
    supports: Callable[..., Support] | None = None,
    inplace: bool = False,
    example: Callable[[], tuple[tuple[Any, ...], dict[str, Any]] | None] | None = None,
    same_result: Callable[..., str | None] | None = None,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """
    Register a function as a kernel of a kernelizable function of py123d_garage; the first registered kernel that
    supports a call runs it.

    Args:
        target: the kernelizable function it replaces, whose signature it takes
        supports: called with the call's arguments; True runs the kernel, False or a reason runs the next kernel or
            native torch. None supports every call.
        inplace: the kernel changes its arguments; the check compares them on copies
        example: builds a call for the check when the checked step never calls the function, None where it cannot
        same_result: for outputs that are not unique, the check's comparison of the kernel's output with native
            torch's, given both and the call's arguments: None where both are right, else what differs

    Returns:
        the decorator, which returns the function unchanged
    """

    def register(implementation: Callable[..., Any]) -> Callable[..., Any]:
        KERNELS.append(
            Kernel(
                target,
                implementation,
                supports if supports is not None else lambda *_args, **_kwargs: True,
                f"{implementation.__module__}.{implementation.__qualname__}",
                inplace,
                example,
                same_result,
            ),
        )
        return implementation

    return register


def _tensors(value: Any) -> Iterator[Tensor]:
    """
    Walk the tensors inside a call's argument.

    Args:
        value: the argument

    Yields:
        every tensor in it, parameters of modules included
    """
    if isinstance(value, Tensor):
        yield value
    elif isinstance(value, torch.nn.Module):
        yield from value.parameters()
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _tensors(item)


def _shape_key(args: tuple[Any, ...], kwargs: dict[str, Any]) -> str:
    """
    Describe a call's tensor arguments.

    Args:
        args: the positional arguments
        kwargs: the keyword arguments

    Returns:
        the shapes and dtypes, in order
    """
    parts = [
        f"{tuple(tensor.shape)}:{str(tensor.dtype).removeprefix('torch.')}"
        for value in (*args, *kwargs.values())
        for tensor in ([value] if isinstance(value, Tensor) else [])
    ]
    return " ".join(parts)


def _relative_error(output: Any, native: Any) -> float:
    """
    The largest difference between a kernel's output and native torch's, relative to the native magnitude.

    Args:
        output: the kernel's output, a tensor or a tuple of tensors
        native: the native output of the same structure

    Returns:
        max |output - native| / max |native| over the outputs; inf when the structures differ
    """
    outputs, natives = list(_tensors(output)), list(_tensors(native))
    if len(outputs) != len(natives):
        return float("inf")
    worst = 0.0
    for kernel_tensor, native_tensor in zip(outputs, natives, strict=True):
        if kernel_tensor.shape != native_tensor.shape:
            return float("inf")
        native_float = native_tensor.detach().double()
        scale = float(native_float.abs().max()) if native_float.numel() else 0.0
        error = float((kernel_tensor.detach().double() - native_float).abs().max()) if native_float.numel() else 0.0
        worst = max(worst, error / max(scale, 1e-6))
    return worst


def _reference_copy(value: Any) -> Any:
    """
    A float64 copy of a call's argument for the reference: floating tensors and modules in float64, detached from the
    graph and requiring gradients where the original does; everything else as it is.

    Args:
        value: the argument

    Returns:
        the copy
    """
    if isinstance(value, Tensor):
        if not value.is_floating_point():
            return value
        return value.detach().to(torch.float64).requires_grad_(value.requires_grad)
    if isinstance(value, torch.nn.Module):
        return copy.deepcopy(value).to(torch.float64)
    if isinstance(value, (tuple, list)):
        return type(value)(_reference_copy(item) for item in value)
    return value


def _clone_copy(value: Any) -> Any:
    """
    A detached clone of a call's argument for an in-place kernel's native run.

    Args:
        value: the argument

    Returns:
        the clone
    """
    if isinstance(value, Tensor):
        return value.detach().clone()
    if isinstance(value, (tuple, list)):
        return type(value)(_clone_copy(item) for item in value)
    return value


def _detached_copy(value: Any) -> Any:
    """
    A call's argument cut from the step's graph for the gradient check: floating tensors detached and requiring
    gradients where the original does, so an input's gradient is the function's own and not one through an input
    computed from it; everything else, modules included, as it is.

    Args:
        value: the argument

    Returns:
        the copy
    """
    if isinstance(value, Tensor):
        if not value.is_floating_point():
            return value
        return value.detach().requires_grad_(value.requires_grad)
    if isinstance(value, (tuple, list)):
        return type(value)(_detached_copy(item) for item in value)
    return value


def _dtype_eps(tensors: Sequence[Tensor]) -> float:
    """
    The largest epsilon among the floating tensors' dtypes.

    Args:
        tensors: the tensors

    Returns:
        the epsilon, 0 without floating tensors
    """
    return max((torch.finfo(tensor.dtype).eps for tensor in tensors if tensor.is_floating_point()), default=0.0)


def _round_to_coarser(cotangent: Tensor, *dtypes: torch.dtype) -> Tensor:
    """
    A float64 cotangent rounded through the floating dtype of the fewest mantissa bits among the given ones.

    Args:
        cotangent: the float64 cotangent
        *dtypes: the outputs' dtypes

    Returns:
        the rounded cotangent, still float64
    """
    floating = [dtype for dtype in dtypes if dtype.is_floating_point]
    if not floating:
        return cotangent
    coarsest = max(floating, key=lambda dtype: torch.finfo(dtype).eps)
    return cotangent.to(coarsest).to(torch.float64)


def _gradient_inputs(args: tuple[Any, ...], kwargs: dict[str, Any]) -> list[Tensor]:
    """
    The floating tensors of a call, module parameters included, that require gradients, in argument order.

    Args:
        args: the positional arguments
        kwargs: the keyword arguments

    Returns:
        the tensors
    """
    return [
        tensor
        for value in (*args, *kwargs.values())
        for tensor in _tensors(value)
        if tensor.is_floating_point() and tensor.requires_grad
    ]


def _input_gradients(
    outputs: Sequence[Tensor],
    inputs: Sequence[Tensor],
    cotangents: Sequence[Tensor],
) -> list[Tensor | None]:
    """
    The gradients of the outputs, weighted by the cotangents, with respect to the inputs.

    Args:
        outputs: the outputs that require gradients
        inputs: the inputs
        cotangents: one per output, in float64

    Returns:
        one gradient per input, None where an input does not reach the outputs
    """
    return list(
        torch.autograd.grad(
            list(outputs),
            list(inputs),
            grad_outputs=[cotangent.to(output.dtype) for output, cotangent in zip(outputs, cotangents, strict=True)],
            allow_unused=True,
        ),
    )


def _gradient_error(gradient: Tensor | None, reference: Tensor | None) -> float:
    """
    The relative error of one input gradient against the reference's.

    Args:
        gradient: the gradient, None for none
        reference: the reference gradient, None for none

    Returns:
        0 when neither exists, inf when only one does, else the relative error
    """
    if gradient is None and reference is None:
        return 0.0
    if gradient is None or reference is None:
        present = gradient if gradient is not None else reference
        assert present is not None
        return 0.0 if not bool(present.ne(0).any()) else float("inf")
    return _relative_error(gradient, reference)


def _has_dropout(bound: inspect.BoundArguments) -> bool:
    """
    Whether a call draws dropout, which a kernel and native torch draw differently.

    Args:
        bound: the call's arguments bound to the target's signature

    Returns:
        True where an argument named dropout_p is positive
    """
    dropout_p = bound.arguments.get("dropout_p")
    return isinstance(dropout_p, (int, float)) and dropout_p > 0.0


class Dispatcher:
    """The replacement of one kernelizable function: its kernels in registration order, then native torch."""

    def __init__(self, target: Kernelizable[Any, Any], kernels: Sequence[Kernel]) -> None:
        """
        Build the dispatcher.

        Args:
            target: the kernelizable function
            kernels: its kernels, in registration order
        """
        self.target = target
        self.kernels = list(kernels)
        self.checking = False
        self._signature = inspect.signature(target.native)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """
        Run the first kernel that supports the call, or native torch.

        Args:
            *args: the call's positional arguments
            **kwargs: the call's keyword arguments

        Returns:
            the function's result
        """
        for candidate in self.kernels:
            if candidate.state == "failed":
                continue
            candidate.calls += 1
            try:
                support = candidate.supports(*args, **kwargs)
            except Exception as error:
                self._fail(candidate, f"supports() raised {type(error).__name__}: {error}")
                continue
            if support is not True:
                candidate.fallbacks[support if isinstance(support, str) else "declined"] += 1
                continue
            if self.checking:
                result = self._checked_call(candidate, args, kwargs)
            else:
                try:
                    result = candidate.implementation(*args, **kwargs)
                except Exception as error:
                    self._fail(candidate, f"raised {type(error).__name__}: {error}")
                    continue
            if result is not _FAILED:
                candidate.kernel_calls += 1
                return result
            if candidate.inplace:
                return None
        return self.target.native(*args, **kwargs)

    def _checked_call(self, candidate: Kernel, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        """
        Run a kernel on a call next to native torch and a float64 reference of it, and fail the kernel where its output
        or, for a call that builds a graph, an input gradient is further from the reference than native torch's.

        Args:
            candidate: the kernel
            args: the call's positional arguments
            kwargs: the call's keyword arguments

        Returns:
            the kernel's result, or _FAILED; after a failed in-place kernel the arguments hold native torch's result
        """
        candidate.shapes.add(_shape_key(args, kwargs))
        if candidate.inplace:
            return self._checked_inplace_call(candidate, args, kwargs)
        if _has_dropout(self._signature.bind(*args, **kwargs)):
            try:
                result = candidate.implementation(*args, **kwargs)
            except Exception as error:
                self._fail(candidate, f"raised {type(error).__name__}: {error}")
                return _FAILED
            candidate.unchecked["dropout"] += 1
            return result
        try:
            native = self.target.native(*args, **kwargs)
            result = candidate.implementation(*args, **kwargs)
        except Exception as error:
            self._fail(candidate, f"raised {type(error).__name__}: {error}")
            return _FAILED
        if candidate.same_result is not None:
            try:
                difference = candidate.same_result(result, native, *args, **kwargs)
            except Exception as error:
                difference = f"same_result raised {type(error).__name__}: {error}"
            if difference is not None:
                self._fail(candidate, difference)
                return _FAILED
            return result
        device_type = next((tensor.device.type for tensor in _tensors(args)), "cpu")
        try:
            reference_args, reference_kwargs = _reference_copy(args), _reference_copy(kwargs)
            with torch.autocast(device_type=device_type, enabled=False):
                reference = self.target.native(*reference_args, **reference_kwargs)
        except Exception as error:
            # No float64 reference (out of memory, or an op without float64): compare against native torch only.
            candidate.unchecked[f"against float64: {type(error).__name__}"] += 1
            if device_type == "cuda":
                torch.cuda.empty_cache()
            error_vs_native = _relative_error(result, native)
            candidate.max_error = max(candidate.max_error, error_vs_native)
            if error_vs_native > _CHECK_EPS_FACTOR * _BF16_EPS:
                self._fail(candidate, f"differs from native torch by {error_vs_native:.2e} of the output magnitude")
                return _FAILED
            return result
        kernel_error = _relative_error(result, reference)
        native_error = _relative_error(native, reference)
        candidate.max_error = max(candidate.max_error, kernel_error)
        candidate.max_native_error = max(candidate.max_native_error, native_error)
        allowed = _NATIVE_ERROR_FACTOR * native_error + _DTYPE_EPS_FACTOR * _dtype_eps(list(_tensors(result)))
        if kernel_error > allowed:
            self._fail(
                candidate,
                f"output {kernel_error:.2e} from float64 against native torch's {native_error:.2e} (allowed {allowed:.2e})",
            )
            return _FAILED
        try:
            gradients_match = self._gradients_match(
                candidate,
                args,
                kwargs,
                reference_args,
                reference_kwargs,
                reference,
            )
        except Exception as error:
            self._fail(candidate, f"the gradient check raised {type(error).__name__}: {error}")
            return _FAILED
        if not gradients_match:
            return _FAILED
        return result

    def _gradients_match(
        self,
        candidate: Kernel,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        reference_args: tuple[Any, ...],
        reference_kwargs: dict[str, Any],
        reference: Any,
    ) -> bool:
        """
        Send one random output gradient back through the kernel, native torch and the reference, and compare the input
        gradients. The kernel and native torch run once more on inputs cut from the step's graph, like the reference's:
        a backward through the live inputs would free the step's graph where one input is computed from another, and
        would add that path to the input's gradient.

        Args:
            candidate: the kernel
            args: the call's positional arguments
            kwargs: the call's keyword arguments
            reference_args: the reference's positional arguments
            reference_kwargs: the reference's keyword arguments
            reference: the reference's output

        Returns:
            False after failing the kernel
        """
        args, kwargs = _detached_copy(args), _detached_copy(kwargs)
        inputs = _gradient_inputs(args, kwargs)
        reference_inputs = _gradient_inputs(reference_args, reference_kwargs)
        if not inputs or len(inputs) != len(reference_inputs):
            return True
        result = candidate.implementation(*args, **kwargs)
        native = self.target.native(*args, **kwargs)
        outputs, native_outputs, reference_outputs = (list(_tensors(value)) for value in (result, native, reference))
        graph = [index for index, output in enumerate(outputs) if output.requires_grad]
        if not graph:
            return True
        if not all(native_outputs[index].requires_grad and reference_outputs[index].requires_grad for index in graph):
            self._fail(candidate, "builds a graph where native torch builds none")
            return False
        generator = torch.Generator(device=reference_outputs[graph[0]].device).manual_seed(_COTANGENT_SEED)
        # All three get the same output gradient, rounded to the coarser of the kernel's and native torch's output
        # dtype: a kernel that returns bf16 where native torch returns fp32 (for a bf16 matmul after it) would
        # otherwise fail on the rounding of the cotangent, not on its backward. Its bf16 output is the forward
        # check's to judge.
        cotangents = [
            _round_to_coarser(
                torch.randn(
                    reference_outputs[index].shape,
                    generator=generator,
                    device=reference_outputs[index].device,
                    dtype=torch.float64,
                ),
                outputs[index].dtype,
                native_outputs[index].dtype,
            )
            for index in graph
        ]
        try:
            kernel_gradients = _input_gradients([outputs[i] for i in graph], inputs, cotangents)
            native_gradients = _input_gradients([native_outputs[i] for i in graph], inputs, cotangents)
            reference_gradients = _input_gradients([reference_outputs[i] for i in graph], reference_inputs, cotangents)
        except Exception as error:
            self._fail(candidate, f"backward raised {type(error).__name__}: {error}")
            return False
        candidate.gradient_checks += 1
        for index, (kernel_gradient, native_gradient, reference_gradient) in enumerate(
            zip(kernel_gradients, native_gradients, reference_gradients, strict=True),
        ):
            kernel_error = _gradient_error(kernel_gradient, reference_gradient)
            native_error = _gradient_error(native_gradient, reference_gradient)
            candidate.max_gradient_error = max(candidate.max_gradient_error, kernel_error)
            candidate.max_native_gradient_error = max(candidate.max_native_gradient_error, native_error)
            eps = _dtype_eps([gradient for gradient in (kernel_gradient, inputs[index]) if gradient is not None])
            allowed = _NATIVE_ERROR_FACTOR * native_error + _DTYPE_EPS_FACTOR * eps
            if kernel_error > allowed:
                self._fail(
                    candidate,
                    f"gradient of input {index} ({tuple(inputs[index].shape)}) {kernel_error:.2e} from float64 against "
                    f"native torch's {native_error:.2e} (allowed {allowed:.2e})",
                )
                return False
        return True

    def _checked_inplace_call(self, candidate: Kernel, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        """
        Run an in-place kernel on the call's arguments, native torch on clones and the float64 reference on float64
        copies, and compare the changed floating arguments.

        Args:
            candidate: the kernel
            args: the call's positional arguments
            kwargs: the call's keyword arguments

        Returns:
            the kernel's result, or _FAILED with the arguments holding native torch's result
        """
        device_type = next((tensor.device.type for tensor in _tensors(args)), "cpu")
        try:
            native_args, native_kwargs = _clone_copy(args), _clone_copy(kwargs)
            reference_args, reference_kwargs = _reference_copy(args), _reference_copy(kwargs)
            self.target.native(*native_args, **native_kwargs)
            with torch.autocast(device_type=device_type, enabled=False), torch.no_grad():
                self.target.native(*reference_args, **reference_kwargs)
        except Exception as error:
            candidate.unchecked[f"native or reference raised {type(error).__name__}"] += 1
            return candidate.implementation(*args, **kwargs)
        kernel_tensors = [tensor for value in (*args, *kwargs.values()) for tensor in _tensors(value)]
        native_tensors = [tensor for value in (*native_args, *native_kwargs.values()) for tensor in _tensors(value)]
        reference_tensors = [
            tensor for value in (*reference_args, *reference_kwargs.values()) for tensor in _tensors(value)
        ]

        def keep_native(reason: str) -> None:
            # The kernel already changed the real buffers; native torch's result replaces it, so native never runs twice.
            with torch.no_grad():
                for kernel_tensor, native_tensor in zip(kernel_tensors, native_tensors, strict=True):
                    kernel_tensor.copy_(native_tensor)
            self._fail(candidate, reason)

        try:
            result = candidate.implementation(*args, **kwargs)
        except Exception as error:
            keep_native(f"raised {type(error).__name__}: {error}")
            return _FAILED
        for kernel_tensor, native_tensor, reference_tensor in zip(
            kernel_tensors,
            native_tensors,
            reference_tensors,
            strict=True,
        ):
            if not kernel_tensor.is_floating_point():
                continue
            kernel_error = _relative_error(kernel_tensor, reference_tensor)
            native_error = _relative_error(native_tensor, reference_tensor)
            candidate.max_error = max(candidate.max_error, kernel_error)
            candidate.max_native_error = max(candidate.max_native_error, native_error)
            allowed = _NATIVE_ERROR_FACTOR * native_error + _DTYPE_EPS_FACTOR * _dtype_eps([kernel_tensor])
            if kernel_error > allowed:
                keep_native(
                    f"argument {tuple(kernel_tensor.shape)} {kernel_error:.2e} from float64 against native torch's "
                    f"{native_error:.2e} (allowed {allowed:.2e})",
                )
                return _FAILED
        return result

    def _fail(self, candidate: Kernel, reason: str) -> None:
        """
        Take a kernel out of this run.

        Args:
            candidate: the kernel
            reason: what went wrong
        """
        if candidate.state != "failed":
            candidate.state = "failed"
            candidate.reason = reason
            LOG.warning(f"Extensions: {candidate.name} is off for this run: {reason}")


_FAILED = object()


def _fast_path(target: Kernelizable[Any, Any], kernels: Sequence[Kernel]) -> Callable[..., Any]:
    """
    The replacement a kernelizable function runs after the check: the first active kernel that supports a call, else
    native torch. Pure Python over tensor metadata, so torch.compile traces through it and a recorded step replays
    it; it counts nothing and catches nothing, since the check already ran every kernel.

    Args:
        target: the kernelizable function
        kernels: its active kernels, in registration order

    Returns:
        the replacement
    """
    pairs = [(candidate.supports, candidate.implementation) for candidate in kernels]
    native = target.native

    def fast(*args: Any, **kwargs: Any) -> Any:
        for supports, implementation in pairs:
            if supports(*args, **kwargs) is True:
                return implementation(*args, **kwargs)
        return native(*args, **kwargs)

    return fast


def install() -> list[Dispatcher]:
    """
    Set a dispatcher on every kernelizable function that has kernels.

    Returns:
        the dispatchers
    """
    dispatchers: list[Dispatcher] = []
    for target in KERNELIZABLES:
        kernels = [candidate for candidate in KERNELS if candidate.target is target]
        if kernels:
            dispatcher = Dispatcher(target, kernels)
            target.replacement = dispatcher
            dispatchers.append(dispatcher)
    return dispatchers


def _zero_dropout(module: torch.nn.Module) -> Callable[[], None]:
    """
    Set every dropout probability inside a module to zero: nn.Dropout's p, nn.MultiheadAttention's dropout and the
    float dropout attributes of the fusion transformer's attention; a kernel and native torch draw different masks.

    Args:
        module: the module

    Returns:
        restores the probabilities
    """
    saved: list[tuple[torch.nn.Module, str, float]] = []
    for child in module.modules():
        for name in ("p", "dropout"):
            value = getattr(child, name, None)
            if isinstance(value, float) and (name == "p") == isinstance(child, torch.nn.Dropout):
                saved.append((child, name, value))
                setattr(child, name, 0.0)

    def restore() -> None:
        for child, name, value in saved:
            setattr(child, name, value)

    return restore


def _run_step_leaving_no_trace(policy: torch.nn.Module, run_step: Callable[[], None]) -> None:
    """
    Run the step with dropout off and put the policy's buffers and gradients back afterwards.

    Args:
        policy: the policy the step runs
        run_step: the step
    """
    saved_buffers = {name: buffer.clone() for name, buffer in policy.named_buffers()}
    saved_gradients = {name: parameter.grad for name, parameter in policy.named_parameters()}
    restore_dropout = _zero_dropout(policy)
    try:
        run_step()
    finally:
        restore_dropout()
        for name, buffer in policy.named_buffers():
            buffer.copy_(saved_buffers[name])
        for name, parameter in policy.named_parameters():
            parameter.grad = saved_gradients[name]


def _check_examples(dispatchers: Sequence[Dispatcher]) -> None:
    """
    Check the kernels the step never reached on their own example call, e.g. the optimizer update.

    Args:
        dispatchers: the checking dispatchers, one per kernelizable function with kernels
    """
    by_target = {id(dispatcher.target): dispatcher for dispatcher in dispatchers}
    for candidate in KERNELS:
        if candidate.state == "failed" or candidate.calls or candidate.example is None:
            continue
        dispatcher = by_target.get(id(candidate.target))
        if dispatcher is None:
            continue
        try:
            built = candidate.example()
        except Exception as error:
            candidate.fallbacks[f"example raised {type(error).__name__}"] += 1
            continue
        if built is None:
            continue
        args, kwargs = built
        candidate.calls += 1
        try:
            support = candidate.supports(*args, **kwargs)
        except Exception as error:
            dispatcher._fail(candidate, f"supports() raised {type(error).__name__}: {error}")
            continue
        if support is not True:
            candidate.fallbacks[support if isinstance(support, str) else "declined"] += 1
            continue
        try:
            checked = dispatcher._checked_call(candidate, args, kwargs)
        except Exception as error:
            dispatcher._fail(candidate, f"the example check raised {type(error).__name__}: {error}")
            continue
        if checked is not _FAILED:
            candidate.kernel_calls += 1
            candidate.reason = "checked on its example call; the step does not call it"


def _package_digest(package_dir: Path) -> str:
    """
    A sha256 over the package's .py and .so files: the digest of `find . -type f \\( -name '*.py' -o -name '*.so' \\)
    | LC_ALL=C sort | xargs sha256sum | sha256sum` in the package directory, so a shell prints the same one.

    Args:
        package_dir: the directory of the installed package

    Returns:
        the hex digest
    """
    files = {
        f"./{file.relative_to(package_dir).as_posix()}": file
        for pattern in ("*.py", "*.so")
        for file in package_dir.rglob(pattern)
    }
    lines = (f"{hashlib.sha256(files[name].read_bytes()).hexdigest()}  {name}\n" for name in sorted(files))
    return hashlib.sha256("".join(lines).encode()).hexdigest()


def prepare(run_step: Callable[[], None], report_dir: Path | None, policy: torch.nn.Module | None = None) -> None:
    """
    Try every kernel against native torch inside one eager step, keep the ones that pass, and write the report.

    Args:
        run_step: runs one eager forward and backward of the policy on a real batch
        report_dir: where extensions_report.json goes; None writes none
        policy: the policy the step runs, whose dropout the check turns off and whose buffers and gradients it puts
            back; None runs the step as it is
    """
    package_digest = _package_digest(_PACKAGE_DIR)
    LOG.info(f"Extensions: package {_PACKAGE_DIR}, sha256 {package_digest}")
    dispatchers = install()
    started = time.perf_counter()
    for dispatcher in dispatchers:
        dispatcher.checking = True
    try:
        if policy is None:
            run_step()
        else:
            _run_step_leaving_no_trace(policy, run_step)
        _check_examples(dispatchers)
    except Exception as error:
        # The check itself must never end a run: every kernel goes, native torch trains.
        LOG.warning(f"Extensions: the check step raised {type(error).__name__}: {error}; every kernel is off")
        for candidate in KERNELS:
            if candidate.state != "failed":
                candidate.state = "failed"
                candidate.reason = f"the check step raised {type(error).__name__}"
    finally:
        for dispatcher in dispatchers:
            dispatcher.checking = False
    for candidate in KERNELS:
        if candidate.state == "failed":
            continue
        if candidate.kernel_calls:
            candidate.state = "active"
        elif candidate.calls:
            candidate.state = "skipped"
            candidate.reason = "; ".join(f"{reason} x{count}" for reason, count in candidate.fallbacks.most_common(3))
        else:
            candidate.state = "unused"
            candidate.reason = "its function was not called"
    # The checking dispatchers go; the active kernels stay behind a plain function per target.
    for dispatcher in dispatchers:
        active = [candidate for candidate in dispatcher.kernels if candidate.state == "active"]
        dispatcher.target.replacement = _fast_path(dispatcher.target, active) if active else None
    active = sum(candidate.state == "active" for candidate in KERNELS)
    summary = ", ".join(f"{candidate.name} {candidate.state} ({candidate.reason})" for candidate in KERNELS)
    seconds = time.perf_counter() - started
    LOG.info(f"Extensions: {active} of {len(KERNELS)} kernels active after a {seconds:.1f} s check; {summary}")
    if report_dir is not None:
        report = {
            "package": {"path": str(_PACKAGE_DIR), "sha256": package_digest},
            "device": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
            "built_architectures": list(BUILT_ARCHITECTURES),
            "failed_families": dict(FAILED_FAMILIES),
            "kernels": [candidate.report() for candidate in KERNELS],
            "kernelizables_without_kernels": [
                repr(target) for target in KERNELIZABLES if not any(k.target is target for k in KERNELS)
            ],
        }
        (report_dir / "extensions_report.json").write_text(json.dumps(report, indent=2) + "\n")
