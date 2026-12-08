# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""
Triton kernel of NAdamW's update, with or without Nesterov's look-ahead: the clip scale, AdamW moments, weight decay
and update in one pass.

The hyperparameters come from a device tensor, so a recorded launch replays with the current schedule.
"""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportUnknownParameterType=false, reportMissingParameterType=false

from __future__ import annotations

import functools
from typing import Any

import torch
from torch import Tensor

from py123d_garage.training.nadamw import clip_adamw_update
from py123d_garage_extensions.registry import kernel


@functools.cache
def clip_adamw_kernel() -> Any:
    """
    Build the fused clip and AdamW kernel on first use, so the package imports without triton; NESTEROV compiles the
    NAdamW variant, whose update takes the new first moment one step ahead, beta1 * m + (1 - beta1) * g.

    The complements of the betas arrive precomputed: a Python float reaches the kernel as float32, and 1.0 - 0.999
    formed from the rounded value is off by 1.3e-5 relative, where the complement rounded on its own is exact to 1e-8.

    Returns:
        the Triton kernel
    """
    import triton
    import triton.language as tl

    @triton.jit
    def clip_adamw(
        p_ptr,
        g_ptr,
        m_ptr,
        v_ptr,
        scale_ptr,
        hyperparameters_ptr,
        n_elements,
        beta1,
        one_minus_beta1,
        beta2,
        one_minus_beta2,
        eps,
        weight_decay,
        NESTEROV: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < n_elements
        lr = tl.load(hyperparameters_ptr)
        step_size = tl.load(hyperparameters_ptr + 1)
        bias2_sqrt = tl.load(hyperparameters_ptr + 2)
        scale = tl.load(scale_ptr)
        # A scale of 0 skips the step: the parameters and moments keep their values; the gradient is selected away,
        # since a non-finite gradient times 0 is still not finite.
        skip = scale == 0.0
        g = tl.where(skip, 0.0, tl.load(g_ptr + offsets, mask=mask, other=0.0) * scale)
        p_old = tl.load(p_ptr + offsets, mask=mask, other=0.0)
        m_old = tl.load(m_ptr + offsets, mask=mask, other=0.0)
        v_old = tl.load(v_ptr + offsets, mask=mask, other=0.0)
        m = beta1 * m_old + one_minus_beta1 * g
        v = beta2 * v_old + one_minus_beta2 * g * g
        # Resolved at compile time: NESTEROV is a constexpr.
        numerator = beta1 * m + one_minus_beta1 * g if NESTEROV else m
        p = p_old * (1.0 - lr * weight_decay) - step_size * numerator / (tl.sqrt(v) / bias2_sqrt + eps)
        tl.store(p_ptr + offsets, tl.where(skip, p_old, p), mask=mask)
        tl.store(m_ptr + offsets, tl.where(skip, m_old, m), mask=mask)
        tl.store(v_ptr + offsets, tl.where(skip, v_old, v), mask=mask)

    return clip_adamw


_BLOCK_SIZE = 2048
_NUM_WARPS = 8


def _example_update() -> tuple[tuple[Any, ...], dict[str, Any]] | None:
    """
    One update of a million-parameter group at step 10, for the check: the training step it checks has no optimizer
    step. Odd length, so the last block is partial.

    Returns:
        the call's arguments, or None without CUDA
    """
    if not torch.cuda.is_available():
        return None
    generator = torch.Generator(device="cuda").manual_seed(0)
    num_elements = (1 << 20) + 3
    params = torch.randn(num_elements, device="cuda", generator=generator) * 0.05
    grads = torch.randn(num_elements, device="cuda", generator=generator) * 1e-3
    exp_avg = torch.randn(num_elements, device="cuda", generator=generator) * 1e-4
    exp_avg_sq = torch.rand(num_elements, device="cuda", generator=generator) * 1e-7
    beta1, beta2, lr, step = 0.9, 0.999, 3e-4, 10
    hyperparameters = torch.tensor(
        [lr, lr / (1.0 - beta1**step), (1.0 - beta2**step) ** 0.5],
        device="cuda",
    )
    scale = torch.tensor(0.8, device="cuda")
    return (params, grads, exp_avg, exp_avg_sq, scale, hyperparameters, beta1, beta2, 1e-8, 0.01), {"nesterov": True}


def _supports(params: Tensor, *_args: Any, **_kwargs: Any) -> bool | str:
    """
    Take every update on CUDA, with and without Nesterov's look-ahead.

    Args:
        params: the group's parameters, flat
        *_args: the call's other positional arguments
        **_kwargs: the call's other keyword arguments

    Returns:
        True, or the reason the kernel declines
    """
    return params.is_cuda or "needs CUDA"


@kernel(clip_adamw_update, supports=_supports, inplace=True, example=_example_update)
def clip_adamw_update_triton(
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
    clip_adamw_update as one Triton pass over the group's buffers.

    Args:
        params: the group's parameters, flat
        grads: their gradients, flat
        exp_avg: the first moments, flat
        exp_avg_sq: the second moments, flat
        scale: the model's clip scale, a scalar on the device; 0 skips the step
        hyperparameters: the group's learning rate, step size and root of the second-moment bias correction
        beta1: the first moment's decay
        beta2: the second moment's decay
        eps: the term added to the denominator
        weight_decay: the decoupled weight decay
        nesterov: NAdamW's look-ahead, a compile-time switch of the kernel
    """
    num_elements = params.numel()
    if num_elements == 0:
        return
    clip_adamw_kernel()[(-(-num_elements // _BLOCK_SIZE),)](
        params,
        grads,
        exp_avg,
        exp_avg_sq,
        scale,
        hyperparameters,
        num_elements,
        beta1,
        1.0 - beta1,
        beta2,
        1.0 - beta2,
        eps,
        weight_decay,
        NESTEROV=nesterov,
        BLOCK=_BLOCK_SIZE,
        num_warps=_NUM_WARPS,
    )
