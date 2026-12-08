# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""
What every CUDA kernel of the package needs from the GPU, and unsupported_reason, which a kernel's supports() asks before the
device runs it.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

try:
    from py123d_garage_extensions._build import ARCHITECTURES as _BUILT_ARCHITECTURES
except ImportError:  # a source tree setup.py has not built yet
    _BUILT_ARCHITECTURES: tuple[str, ...] = ()


@dataclass(frozen=True)
class OpSupport:
    """The requirements of one kernel family: a forward op with its backward and helper ops."""

    ops: tuple[str, ...]
    capability: tuple[int, int]
    sm90a_only: bool
    shared_memory_bytes: int


OPS: dict[str, OpSupport] = {
    "fusion_upsample_add": OpSupport(
        ops=("fusion_upsample_add", "fusion_upsample_add_backward"),
        capability=(8, 0),
        sm90a_only=False,
        shared_memory_bytes=0,
    ),
    "planner_adaptive_norm": OpSupport(
        ops=("planner_adaptive_norm", "planner_adaptive_norm_backward"),
        capability=(8, 0),
        sm90a_only=False,
        shared_memory_bytes=61440,
    ),
    "planner_attention": OpSupport(
        ops=(
            "planner_attention",
            "planner_attention_backward",
            "planner_attention_backward_shared_bytes",
            "planner_dropout_keep",
        ),
        capability=(8, 0),
        sm90a_only=False,
        shared_memory_bytes=46080,
    ),
    "planner_swiglu_linear": OpSupport(
        ops=("planner_swiglu_linear", "planner_swiglu_linear_backward"),
        capability=(9, 0),
        sm90a_only=True,
        shared_memory_bytes=197744,
    ),
    "planner_swiglu_feed_forward": OpSupport(
        ops=("planner_swiglu_feed_forward", "planner_swiglu_feed_forward_backward"),
        capability=(9, 0),
        sm90a_only=True,
        shared_memory_bytes=203408,
    ),
}


def built_architectures() -> tuple[str, ...]:
    """
    Reads the TORCH_CUDA_ARCH_LIST entries setup.py built the package for.

    Returns:
        the entries, such as "9.0a" or "8.0+PTX".
    """
    # Read once at import: an import inside a call breaks the torch.compile graph of every patched module's forward.
    return tuple(_BUILT_ARCHITECTURES)


def _built_for(architecture: str, capability: tuple[int, int]) -> bool:
    """
    Decides whether the code built for one TORCH_CUDA_ARCH_LIST entry runs on a compute capability.

    Args:
        architecture: the entry, such as "9.0a", "12.0" or "8.0+PTX".
        capability: the device's (major, minor).

    Returns:
        whether its cubin runs there, or its PTX compiles there.
    """
    base, plus, _ = architecture.partition("+")
    specific = base.endswith("a")
    major, minor = (int(part) for part in base.rstrip("a").split("."))
    if specific:
        return (major, minor) == capability
    if major == capability[0] and minor <= capability[1]:
        return True
    return bool(plus) and (major, minor) <= capability


def family_of(op: str) -> str:
    """
    Names the registry entry an op belongs to.

    Args:
        op: an op name of torch.ops.py123d_garage_extensions.

    Returns:
        the key of OPS whose ops hold op.
    """
    for name, entry in OPS.items():
        if op in entry.ops:
            return name
    raise KeyError(f"{op} is not in the kernel registry")


# Per (op, device index, shared memory bytes): the reason, or None; a plain dict, which torch.compile traces as a lookup.
_REASONS: dict[tuple[str, int, int], str | None] = {}


def unsupported_reason(
    op: str,
    device: torch.device | int | None = None,
    shared_memory_bytes: int = 0,
) -> str | None:
    """
    Explains why a device cannot run an op, or returns None where it can; cached per device.

    Args:
        op: an op name of torch.ops.py123d_garage_extensions.
        device: the CUDA device; None takes the current one.
        shared_memory_bytes: the dynamic shared memory this call needs when it depends on the shape.

    Returns:
        the reason, naming the op and the device, or None.
    """
    if isinstance(device, torch.device) and device.type != "cuda":
        return f"{op} runs on CUDA devices only; the input is on {device}"
    index = device.index if isinstance(device, torch.device) else device
    if index is None:
        index = torch.cuda.current_device()
    key = (op, index, shared_memory_bytes)
    if key not in _REASONS:
        _REASONS[key] = _unsupported_reason(op, index, shared_memory_bytes)
    return _REASONS[key]


def _unsupported_reason(
    op: str,
    device: int,
    shared_memory_bytes: int,
) -> str | None:
    """
    Explains why a device cannot run an op, or returns None where it can.

    Args:
        op: an op name of torch.ops.py123d_garage_extensions.
        device: the CUDA device; None takes the current one.
        shared_memory_bytes: the dynamic shared memory this call needs when it depends on the shape; the registry's
            entry covers the rest.

    Returns:
        the reason, naming the op and the device, or None.
    """
    entry = OPS[family_of(op)]
    if isinstance(device, torch.device) and device.type != "cuda":
        return f"{op} runs on CUDA devices only; the input is on {device}"
    properties = torch.cuda.get_device_properties(device)
    capability = (properties.major, properties.minor)
    architectures = built_architectures()
    if not any(_built_for(architecture, capability) for architecture in architectures):
        return (
            f"{op}: py123d_garage_extensions was built for {', '.join(architectures)}, not for {properties.name} "
            f"(sm_{properties.major}{properties.minor}); rebuild with TORCH_CUDA_ARCH_LIST={properties.major}.{properties.minor}"
        )
    if entry.sm90a_only and capability != (9, 0):
        return f"{op} is built on sm_90a instructions; {properties.name} is sm_{properties.major}{properties.minor}"
    if capability < entry.capability:
        return (
            f"{op} needs compute capability {entry.capability[0]}.{entry.capability[1]}; "
            f"{properties.name} has {properties.major}.{properties.minor}"
        )
    needed = max(entry.shared_memory_bytes, shared_memory_bytes)
    if needed > properties.shared_memory_per_block_optin:
        return (
            f"{op} needs {needed} bytes of shared memory per block; "
            f"{properties.name} allows {properties.shared_memory_per_block_optin}"
        )
    return None
