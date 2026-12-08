# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""
torch.library.opcheck over every op of torch.ops.py123d_garage_extensions: schemas, fake implementations, autograd
registration and the dispatcher agree; an op without example inputs here fails the sweep.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
pytest.importorskip("py123d_garage_extensions")

from py123d_garage_extensions.cuda_ops import family_of, unsupported_reason

_ops = torch.ops.py123d_garage_extensions
_NAMESPACE = "py123d_garage_extensions::"


def _channels_last(*shape: int, dtype: torch.dtype = torch.bfloat16, grad: bool = False) -> torch.Tensor:
    tensor = torch.randn(*shape, device="cuda").to(dtype).contiguous(memory_format=torch.channels_last)
    return tensor.requires_grad_(grad)


def _dense(*shape: int, dtype: torch.dtype = torch.bfloat16, grad: bool = False) -> torch.Tensor:
    return torch.randn(*shape, device="cuda").to(dtype).requires_grad_(grad)


def _fusion_upsample_add() -> tuple[object, ...]:
    return _channels_last(2, 16, 15, 21, grad=True), _channels_last(2, 16, 5, 7, grad=True)


def _fusion_upsample_add_backward() -> tuple[object, ...]:
    return _channels_last(2, 16, 15, 21), 5, 7


def _attention_inputs() -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor], torch.Tensor]:
    q_src, kv_src = _dense(2, 50, 64), _dense(2, 37, 128)
    norms = [torch.randn(32, device="cuda") * 0.3 + float(index % 2 == 0) for index in range(4)]
    mask = torch.rand(50, 37, device="cuda") > 0.4
    mask[:, 0] = True
    return q_src, kv_src, norms, mask


def _planner_attention() -> tuple[object, ...]:
    q_src, kv_src, norms, mask = _attention_inputs()
    leaves = [tensor.requires_grad_() for tensor in (q_src, kv_src, *norms)]
    return leaves[0], leaves[1], 0, 0, 64, 2, *leaves[2:], mask, 0.1, 1e-5, False


def _planner_attention_backward() -> tuple[object, ...]:
    q_src, kv_src, norms, mask = _attention_inputs()
    out, lse, keep_bits = _ops.planner_attention(q_src, kv_src, 0, 0, 64, 2, *norms, mask, 0.1, 1e-5, False)
    return torch.randn_like(out), q_src, kv_src, 0, 0, 64, 2, *norms, mask, 0.1, keep_bits, 1e-5, out, lse, False


def _planner_attention_backward_shared_bytes() -> tuple[object, ...]:
    return 192, 192, True, True


def _planner_dropout_keep() -> tuple[object, ...]:
    q_src, kv_src, norms, mask = _attention_inputs()
    _, _, keep_bits = _ops.planner_attention(q_src, kv_src, 0, 0, 64, 2, *norms, mask, 0.1, 1e-5, False)
    return keep_bits, 2, 2, 50, 37, mask


def _adaptive_norm_inputs(grad: bool) -> tuple[object, ...]:
    x = _dense(2, 5, 256, dtype=torch.float32, grad=grad)
    branch = _dense(2, 5, 256, grad=grad)
    modulation = _dense(2, 3 * 256, grad=grad)
    gate, shift, scale = modulation[:, :256], modulation[:, 256:512], modulation[:, 512:]
    weight = _dense(256, dtype=torch.float32, grad=grad)
    bias = _dense(256, dtype=torch.float32, grad=grad)
    return x, branch, gate, shift, scale, weight, bias


def _planner_adaptive_norm() -> tuple[object, ...]:
    return *_adaptive_norm_inputs(grad=True), 0.1, 1e-5


def _planner_adaptive_norm_backward() -> tuple[object, ...]:
    x, branch, gate, shift, scale, weight, bias = _adaptive_norm_inputs(grad=False)
    x_out, y, stats, rng = _ops.planner_adaptive_norm(x, branch, gate, shift, scale, weight, bias, 0.1, 1e-5)
    return (
        torch.randn_like(x_out),
        torch.randn_like(y),
        x_out,
        stats,
        branch,
        gate,
        shift,
        scale,
        weight,
        bias,
        0.1,
        rng,
        1e-5,
    )


def _swiglu_inputs(grad: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    x = _dense(4, 64, grad=grad)
    w1 = (torch.randn(32, 64, device="cuda") / 8).to(torch.bfloat16).requires_grad_(grad)
    b1 = _dense(32, grad=grad)
    w2 = (torch.randn(256, 16, device="cuda") / 4).to(torch.bfloat16).requires_grad_(grad)
    b2 = _dense(256, grad=grad)
    return x, w1, b1, w2, b2


def _planner_swiglu_linear() -> tuple[object, ...]:
    x, w1, b1, _, _ = _swiglu_inputs(grad=True)
    return x, w1, b1, 0.1


def _planner_swiglu_linear_backward() -> tuple[object, ...]:
    x, w1, b1, _, _ = _swiglu_inputs(grad=False)
    hidden, gate_value, rng = _ops.planner_swiglu_linear(x, w1, b1, 0.1)
    return torch.randn_like(hidden), x, w1, gate_value, 0.1, rng


def _planner_swiglu_feed_forward() -> tuple[object, ...]:
    return *_swiglu_inputs(grad=True), 0.1


def _planner_swiglu_feed_forward_backward() -> tuple[object, ...]:
    x, w1, b1, w2, b2 = _swiglu_inputs(grad=False)
    out, hidden, gate_value, rng = _ops.planner_swiglu_feed_forward(x, w1, b1, w2, b2, 0.1)
    return torch.randn_like(out), x, w1, w2, hidden, gate_value, 0.1, rng


EXAMPLES: dict[str, Callable[[], tuple[object, ...]]] = {
    "fusion_upsample_add": _fusion_upsample_add,
    "fusion_upsample_add_backward": _fusion_upsample_add_backward,
    "planner_attention": _planner_attention,
    "planner_attention_backward": _planner_attention_backward,
    "planner_attention_backward_shared_bytes": _planner_attention_backward_shared_bytes,
    "planner_dropout_keep": _planner_dropout_keep,
    "planner_adaptive_norm": _planner_adaptive_norm,
    "planner_adaptive_norm_backward": _planner_adaptive_norm_backward,
    "planner_swiglu_linear": _planner_swiglu_linear,
    "planner_swiglu_linear_backward": _planner_swiglu_linear_backward,
    "planner_swiglu_feed_forward": _planner_swiglu_feed_forward,
    "planner_swiglu_feed_forward_backward": _planner_swiglu_feed_forward_backward,
}


def _registered_ops() -> list[str]:
    return sorted(
        name[len(_NAMESPACE) :] for name in torch._C._dispatch_get_all_op_names() if name.startswith(_NAMESPACE)
    )  # pyright: ignore[reportPrivateUsage]


def test_every_registered_op_has_example_inputs_and_a_registry_entry() -> None:
    ops = _registered_ops()
    assert ops, "no ops registered"
    assert sorted(set(ops) - set(EXAMPLES)) == [], "ops without example inputs"
    assert sorted(set(EXAMPLES) - set(ops)) == [], "examples for ops that are not registered"
    for op in ops:
        family_of(op)


@pytest.mark.parametrize("op", sorted(EXAMPLES))
def test_opcheck(op: str) -> None:
    reason = unsupported_reason(op)
    if reason is not None:
        pytest.skip(reason)
    torch.manual_seed(0)
    torch.library.opcheck(getattr(_ops, op).default, EXAMPLES[op]())
