# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""The dispatcher runs the first kernel that supports a call, drops a kernel that raises or differs, and never fails a run."""

from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import cast

import pytest
import torch
from py123d_garage_extensions import registry
from py123d_garage_extensions.registry import Dispatcher, Kernel, prepare
from torch import Tensor
from typing_extensions import override

from py123d_garage.common.kernelizable import kernelizable


@kernelizable
def double(x: Tensor, factor: float = 2.0) -> Tensor:
    """
    The function under test.

    Args:
        x: the input
        factor: what to multiply by

    Returns:
        x times the factor
    """
    return x * factor


def _call(x: Tensor) -> None:
    double(x)


def _kernel(implementation, supports=None, inplace: bool = False) -> Kernel:
    return Kernel(
        double,
        implementation,
        supports if supports is not None else (lambda *_args, **_kwargs: True),
        implementation.__name__,
        inplace,
    )


@kernelizable
def scale_(x: Tensor, factor: float = 2.0) -> None:
    """
    The in-place function under test.

    Args:
        x: the buffer, multiplied in place
        factor: what to multiply by
    """
    x.mul_(factor)


class _WrongBackward(torch.autograd.Function):
    """The right forward of double with a gradient one factor too large."""

    @override
    @staticmethod
    def forward(ctx: torch.autograd.function.FunctionCtx, x: Tensor, factor: float) -> Tensor:  # pyright: ignore[reportIncompatibleMethodOverride]
        ctx.factor = factor  # pyright: ignore[reportAttributeAccessIssue]
        return x * factor

    @override
    @staticmethod
    def backward(ctx: torch.autograd.function.FunctionCtx, grad: Tensor) -> tuple[Tensor, None]:  # pyright: ignore[reportIncompatibleMethodOverride]
        return grad * (ctx.factor + 1.0), None  # pyright: ignore[reportAttributeAccessIssue]


def _inplace_kernel(implementation) -> Kernel:
    return Kernel(scale_, implementation, lambda *_args, **_kwargs: True, implementation.__name__, True)


def _call_with_backward(x: Tensor) -> None:
    double(x).sum().backward()


@pytest.fixture(autouse=True)
def _isolated_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(registry, "KERNELS", [])
    monkeypatch.setattr(registry, "KERNELIZABLES", [double, scale_])
    double.replacement = None
    scale_.replacement = None


def test_the_first_supporting_kernel_runs_and_the_rest_fall_back() -> None:
    declined = _kernel(lambda x, factor=2.0: x * 0.0, supports=lambda x, factor=2.0: "declined on purpose")
    right = _kernel(lambda x, factor=2.0: (x * factor).clone())
    dispatcher = Dispatcher(double, [declined, right])
    double.replacement = dispatcher
    x = torch.arange(4.0)
    torch.testing.assert_close(double(x), x * 2.0)
    torch.testing.assert_close(double(x, factor=3.0), x * 3.0)
    assert right.kernel_calls == 2
    assert declined.fallbacks == {"declined on purpose": 2}


def test_prepare_drops_a_wrong_or_raising_kernel_and_keeps_a_right_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def wrong(x: Tensor, factor: float = 2.0) -> Tensor:
        return x * (factor + 1.0)

    def raising(x: Tensor, factor: float = 2.0) -> Tensor:
        raise RuntimeError("no such kernel")

    def right(x: Tensor, factor: float = 2.0) -> Tensor:
        return (x * factor).clone()

    registry.KERNELS.extend([_kernel(wrong), _kernel(raising), _kernel(right)])
    monkeypatch.setattr(registry, "FAILED_FAMILIES", {"py123d_garage_extensions.cuda_family": "ImportError: no _C"})
    x = torch.arange(4.0)
    prepare(functools.partial(_call, x), tmp_path)
    states = {kernel.name: kernel.state for kernel in registry.KERNELS}
    assert states == {"wrong": "failed", "raising": "failed", "right": "active"}
    assert "from float64 against native torch" in registry.KERNELS[0].reason
    assert "no such kernel" in registry.KERNELS[1].reason
    torch.testing.assert_close(double(x), x * 2.0)
    report = json.loads((tmp_path / "extensions_report.json").read_text())
    assert [row["state"] for row in report["kernels"]] == ["failed", "failed", "active"]
    assert report["failed_families"] == {"py123d_garage_extensions.cuda_family": "ImportError: no _C"}
    assert len(report["package"]["sha256"]) == 64
    assert Path(report["package"]["path"]).is_dir()


def test_after_the_check_only_the_active_kernels_run_as_a_plain_function() -> None:
    def declining(x: Tensor, factor: float = 2.0) -> Tensor:
        return x * 0.0

    def right(x: Tensor, factor: float = 2.0) -> Tensor:
        return (x * factor).clone()

    registry.KERNELS.extend([_kernel(declining, supports=lambda *_a, **_k: "never"), _kernel(right)])
    x = torch.arange(4.0)
    prepare(functools.partial(_call, x), None)
    assert [kernel.state for kernel in registry.KERNELS] == ["skipped", "active"]
    assert not isinstance(double.replacement, Dispatcher)
    torch.testing.assert_close(double(x), x * 2.0)
    assert registry.KERNELS[1].kernel_calls == 1, "the fast path counts nothing"


def test_an_unused_kernel_is_reported_as_such(tmp_path: Path) -> None:
    registry.KERNELS.append(_kernel(lambda x, factor=2.0: x * factor))
    prepare(lambda: None, tmp_path)
    assert registry.KERNELS[0].state == "unused"


def test_a_kernel_with_the_right_output_and_a_wrong_gradient_fails() -> None:
    def wrong_backward(x: Tensor, factor: float = 2.0) -> Tensor:
        return cast(Tensor, _WrongBackward.apply(x, factor))

    registry.KERNELS.append(_kernel(wrong_backward))
    x = torch.randn(64, requires_grad=True)
    prepare(functools.partial(_call_with_backward, x), None)
    assert registry.KERNELS[0].state == "failed"
    assert "gradient of input 0" in registry.KERNELS[0].reason
    assert registry.KERNELS[0].max_error <= 1e-6, "the output was right"


def test_a_right_kernel_passes_the_gradient_check_and_the_step_keeps_its_graph() -> None:
    def right(x: Tensor, factor: float = 2.0) -> Tensor:
        return (x * factor).clone()

    registry.KERNELS.append(_kernel(right))
    x = torch.randn(64, requires_grad=True)
    prepare(functools.partial(_call_with_backward, x), None)
    assert registry.KERNELS[0].state == "active"
    assert registry.KERNELS[0].gradient_checks == 1
    torch.testing.assert_close(x.grad, torch.full_like(x, 2.0), msg="the step's backward still runs through the kernel")


def test_a_kernel_with_a_bf16_output_where_native_returns_fp32_passes_the_gradient_check() -> None:
    def bf16_output(x: Tensor, factor: float = 2.0) -> Tensor:
        return (x * factor).bfloat16()

    registry.KERNELS.append(_kernel(bf16_output))
    x = torch.randn(256, requires_grad=True)
    prepare(functools.partial(_call_with_backward, x), None)
    assert registry.KERNELS[0].state == "active", registry.KERNELS[0].reason
    assert registry.KERNELS[0].gradient_checks == 1


def test_a_wrong_backward_behind_a_bf16_output_still_fails() -> None:
    def wrong_backward_bf16(x: Tensor, factor: float = 2.0) -> Tensor:
        return cast(Tensor, _WrongBackward.apply(x, factor)).bfloat16()

    registry.KERNELS.append(_kernel(wrong_backward_bf16))
    x = torch.randn(256, requires_grad=True)
    prepare(functools.partial(_call_with_backward, x), None)
    assert registry.KERNELS[0].state == "failed"
    assert "gradient of input 0" in registry.KERNELS[0].reason


def test_a_three_percent_error_fails_although_the_old_bf16_tolerance_allowed_it() -> None:
    def three_percent_off(x: Tensor, factor: float = 2.0) -> Tensor:
        return x * factor * 1.03

    registry.KERNELS.append(_kernel(three_percent_off))
    prepare(functools.partial(_call, torch.randn(64)), None)
    assert registry.KERNELS[0].state == "failed"


def test_a_bf16_kernel_that_rounds_like_native_torch_passes() -> None:
    def float32_math_bf16_output(x: Tensor, factor: float = 2.0) -> Tensor:
        return (x.float() * factor).to(x.dtype)

    registry.KERNELS.append(_kernel(float32_math_bf16_output))
    x = torch.randn(256).bfloat16().requires_grad_()
    prepare(functools.partial(_call_with_backward, x), None)
    assert registry.KERNELS[0].state == "active", registry.KERNELS[0].reason


def test_an_inplace_kernel_is_compared_on_copies_and_passes_when_right() -> None:
    def right(x: Tensor, factor: float = 2.0) -> None:
        x.mul_(factor)

    registry.KERNELS.append(_inplace_kernel(right))
    x = torch.arange(4.0)
    prepare(lambda: scale_(x), None)
    assert registry.KERNELS[0].state == "active"
    torch.testing.assert_close(x, torch.arange(4.0) * 2.0)


@pytest.mark.parametrize("failure", ["wrong", "raising"])
def test_a_failing_inplace_kernel_leaves_native_torchs_result_and_native_runs_once(failure: str) -> None:
    def wrong(x: Tensor, factor: float = 2.0) -> None:
        x.mul_(factor + 1.0)

    def raising(x: Tensor, factor: float = 2.0) -> None:
        x.mul_(factor + 5.0)
        raise RuntimeError("half done")

    registry.KERNELS.append(_inplace_kernel(wrong if failure == "wrong" else raising))
    x = torch.arange(4.0)
    prepare(lambda: scale_(x), None)
    assert registry.KERNELS[0].state == "failed"
    assert registry.KERNELS[0].kernel_calls == 0
    assert ("half done" if failure == "raising" else "from float64") in registry.KERNELS[0].reason
    torch.testing.assert_close(x, torch.arange(4.0) * 2.0)


def _example_scale() -> tuple[tuple[Tensor, float], dict[str, Tensor]]:
    return (torch.arange(8.0), 2.0), {}


@pytest.mark.parametrize("right", [True, False])
def test_a_kernel_the_step_never_calls_is_checked_on_its_example(right: bool) -> None:
    def scale_kernel(x: Tensor, factor: float = 2.0) -> None:
        x.mul_(factor if right else factor + 1.0)

    registry.KERNELS.append(
        Kernel(scale_, scale_kernel, lambda *_args, **_kwargs: True, "scale_kernel", True, _example_scale),
    )
    prepare(lambda: None, None)
    assert registry.KERNELS[0].state == ("active" if right else "failed"), registry.KERNELS[0].reason
    assert registry.KERNELS[0].kernel_calls == int(right)
    if right:
        assert "example" in registry.KERNELS[0].reason
        x = torch.arange(4.0)
        scale_(x)
        torch.testing.assert_close(x, torch.arange(4.0) * 2.0)
    else:
        assert "example" not in registry.KERNELS[0].reason


def test_a_check_step_that_raises_turns_every_kernel_off_instead_of_ending_the_run() -> None:
    def right(x: Tensor, factor: float = 2.0) -> Tensor:
        return (x * factor).clone()

    def raising_step() -> None:
        raise RuntimeError("the policy broke")

    registry.KERNELS.append(_kernel(right))
    prepare(raising_step, None)
    assert registry.KERNELS[0].state == "failed"
    x = torch.arange(4.0)
    torch.testing.assert_close(double(x), x * 2.0)


@kernelizable
def add_relu(x: Tensor, other: Tensor) -> Tensor:
    """
    The two-input function under test.

    Args:
        x: the residual stream
        other: what to add, here computed from x

    Returns:
        relu(x + other)
    """
    return (x + other).relu()


def test_an_input_computed_from_another_keeps_the_steps_graph_and_a_local_gradient(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # adaptive_norm(x, sublayer(x)): the check step once freed the sublayer's graph and compared the gradient of x
    # through the sublayer against the reference's local one.
    def right(x: Tensor, other: Tensor) -> Tensor:
        return (x + other).clamp_min(0.0)

    monkeypatch.setattr(registry, "KERNELIZABLES", [add_relu])
    add_relu.replacement = None
    registry.KERNELS.append(Kernel(add_relu, right, lambda *_args, **_kwargs: True, "right", False))
    leaf = torch.randn(64, requires_grad=True)

    def step() -> None:
        x = leaf.tanh()
        add_relu(x, (x * 3.0).sin()).sum().backward()

    prepare(step, None)
    assert registry.KERNELS[0].state == "active", registry.KERNELS[0].reason
    assert registry.KERNELS[0].gradient_checks == 1
    assert registry.KERNELS[0].max_gradient_error <= 1e-6
    add_relu.replacement = None
