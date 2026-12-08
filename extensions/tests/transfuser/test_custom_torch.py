# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""
The custom torch kernels without a test of their own, against a float64 run of native torch: the latent stem run once
(stage_once) and the fusion attention with one QKV GEMM. Outputs and every input and parameter gradient may be at most
twice as far from float64 as native torch's own result in the same dtype, plus two of its epsilons.
"""

from __future__ import annotations

import copy
from collections.abc import Callable

import pytest
import torch
from torch import Tensor, nn

pytest.importorskip("py123d_garage_extensions")

from py123d_garage_extensions.transfuser.custom_torch import fusion_self_attention_fused_qkv, stage_once

from py123d_garage.policy.transfuser.bev_encoder import (
    fusion_self_attention,
    stage_on_identical_samples,
)

_DEVICES_AND_DTYPES = [("cpu", torch.float32)] + (
    [("cuda", torch.float32), ("cuda", torch.bfloat16)] if torch.cuda.is_available() else []
)


def _error(value: Tensor, reference: Tensor) -> float:
    value, reference = value.detach().double(), reference.detach()
    return float((value - reference).abs().max() / reference.abs().max().clamp_min(1e-12))


def _assert_like_native(
    run: Callable[[Callable[..., Tensor], list[Tensor], dict[str, nn.Module]], Tensor],
    kernel: Callable[..., Tensor],
    native: Callable[..., Tensor],
    tensors: list[Tensor],
    modules: dict[str, nn.Module],
    dtype: torch.dtype,
) -> None:
    """
    Run kernel and native torch in dtype and native torch in float64, then compare output and gradients.

    Args:
        run: calls a function on the tensors and modules and returns its output
        kernel: the kernel
        native: the native function
        tensors: the floating inputs, in float64
        modules: the modules the call takes, in float64
        dtype: the dtype kernel and native run in
    """
    results = {}
    for name, function, run_dtype in (
        ("kernel", kernel, dtype),
        ("native", native, dtype),
        ("reference", native, torch.float64),
    ):
        inputs = [tensor.detach().to(run_dtype).requires_grad_() for tensor in tensors]
        run_modules = {key: copy.deepcopy(module).to(run_dtype) for key, module in modules.items()}
        output = run(function, inputs, run_modules)
        cotangent = torch.randn(output.shape, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
        output.backward(cotangent.to(output.device, run_dtype))
        gradients = [tensor.grad for tensor in inputs] + [
            parameter.grad for module in run_modules.values() for parameter in module.parameters()
        ]
        results[name] = (output, gradients)
    eps = torch.finfo(dtype).eps
    for label, kernel_value, native_value, reference_value in [
        ("output", results["kernel"][0], results["native"][0], results["reference"][0]),
        *(
            (f"gradient {index}", kernel_grad, native_grad, reference_grad)
            for index, (kernel_grad, native_grad, reference_grad) in enumerate(
                zip(results["kernel"][1], results["native"][1], results["reference"][1], strict=True),
            )
        ),
    ]:
        assert kernel_value is not None, label
        assert native_value is not None, label
        assert reference_value is not None, label
        kernel_error = _error(kernel_value, reference_value)
        native_error = _error(native_value, reference_value)
        assert kernel_error <= 2.0 * native_error + 2.0 * eps, (label, kernel_error, native_error)


@pytest.mark.parametrize(("device", "dtype"), _DEVICES_AND_DTYPES)
def test_stage_once_matches_running_the_stage_on_every_copy(device: str, dtype: torch.dtype) -> None:
    torch.manual_seed(0)
    # Eval-mode BatchNorm: in train mode one sample's batch statistics equal the copies', but the check compares values.
    stage = nn.Sequential(nn.Conv2d(4, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU(), nn.Conv2d(8, 8, 3, padding=1))
    stage = stage.double().eval().to(device)
    single = torch.randn(1, 4, 6, 6, dtype=torch.float64, device=device)

    def run(function: Callable[..., Tensor], inputs: list[Tensor], modules: dict[str, nn.Module]) -> Tensor:
        return function(modules["stage"], inputs[0], 5)

    _assert_like_native(run, stage_once, stage_on_identical_samples.native, [single], {"stage": stage}, dtype)


@pytest.mark.parametrize(("device", "dtype"), _DEVICES_AND_DTYPES)
def test_fused_qkv_attention_matches_three_projections(device: str, dtype: torch.dtype) -> None:
    torch.manual_seed(0)
    channels, heads = 64, 4
    projections: dict[str, nn.Module] = {
        name: nn.Linear(channels, channels).double().to(device) for name in ("key", "query", "value")
    }
    tokens = torch.randn(2, 24, channels, dtype=torch.float64, device=device)

    def run(function: Callable[..., Tensor], inputs: list[Tensor], modules: dict[str, nn.Module]) -> Tensor:
        return function(inputs[0], modules["key"], modules["query"], modules["value"], heads, 0.0)

    _assert_like_native(
        run,
        fusion_self_attention_fused_qkv,
        fusion_self_attention.native,
        [tokens],
        projections,
        dtype,
    )
