# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""Picks how the ranks all-reduce the gradients: in NCCL symmetric memory over NVLink, or as a bf16 copy."""

from __future__ import annotations

import ctypes
import logging
from typing import NamedTuple

import torch
import torch.distributed as dist

LOG = logging.getLogger(__name__)

# CUdevice_attribute CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED of the CUDA driver API (cuda.h, CUDA 12).
_CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED = 132


class GradientAllReduce(NamedTuple):
    """How the gradients are all-reduced; both off all-reduces the fp32 buffers in ordinary memory."""

    # The fp32 gradient buffers in NCCL symmetric memory.
    symmetric_memory: bool
    # A bf16 copy of each seed's gradient, summed back into the fp32 buffer.
    bf16: bool


def nvlink_multicast_supported(device_index: int) -> bool:
    """
    Tell whether a GPU supports NVLink multicast, which NCCL's symmetric memory kernels need (NVSwitch systems).

    Args:
        device_index: the GPU's index among the visible devices, as torch numbers them

    Returns:
        True if the CUDA driver reports multicast support; False without a driver or on any driver error
    """
    try:
        driver = ctypes.CDLL("libcuda.so.1")
    except OSError:
        return False
    device = ctypes.c_int()
    supported = ctypes.c_int()
    return (
        driver.cuInit(0) == 0
        and driver.cuDeviceGet(ctypes.byref(device), device_index) == 0
        and driver.cuDeviceGetAttribute(ctypes.byref(supported), _CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED, device) == 0
        and supported.value == 1
    )


def choose_gradient_all_reduce(
    symmetric_memory: bool | None,
    bf16: bool | None,
    nvlink_domain: bool,
) -> GradientAllReduce:
    """
    Fill in the settings left to auto: symmetric memory inside one NVLink domain, bf16 outside one.

    Args:
        symmetric_memory: the configured symmetric_gradient_memory; None for auto
        bf16: the configured bf16_gradient_all_reduce; None for auto
        nvlink_domain: whether every rank sits on one node and its GPU has NVLink multicast

    Returns:
        both settings decided; an explicit value always stays
    """
    assert not (symmetric_memory and bf16), "symmetric_gradient_memory and bf16_gradient_all_reduce exclude each other"
    if symmetric_memory is None:
        symmetric_memory = nvlink_domain and not bf16
    if bf16 is None:
        bf16 = not nvlink_domain and not symmetric_memory
    return GradientAllReduce(symmetric_memory=symmetric_memory, bf16=bf16)


def resolve_gradient_all_reduce(symmetric_memory: bool | None, bf16: bool | None, num_nodes: int) -> GradientAllReduce:
    """
    Decide this job's gradient all-reduce; every rank gets the same answer.

    A collective when a setting is left to auto: every rank must call it at the same point.

    Args:
        symmetric_memory: the configured symmetric_gradient_memory; None for auto
        bf16: the configured bf16_gradient_all_reduce; None for auto
        num_nodes: the job's nodes

    Returns:
        both settings decided; both off without a process group of more than one rank, which reduces nothing
    """
    if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
        return GradientAllReduce(symmetric_memory=False, bf16=False)
    if symmetric_memory is not None and bf16 is not None:
        return choose_gradient_all_reduce(symmetric_memory, bf16, nvlink_domain=False)
    device_index = torch.cuda.current_device()
    # The minimum over the ranks: one rank without multicast turns it off for all.
    supported = torch.tensor(int(nvlink_multicast_supported(device_index)), device=f"cuda:{device_index}")
    dist.all_reduce(supported, op=dist.ReduceOp.MIN)  # pyright: ignore[reportUnknownMemberType]
    # NVLink multicast reaches the GPUs of one node only; between nodes the network is the slow link.
    nvlink_domain = bool(supported.item()) and num_nodes == 1
    decided = choose_gradient_all_reduce(symmetric_memory, bf16, nvlink_domain)
    LOG.info(
        f"Gradient all-reduce: symmetric memory {decided.symmetric_memory}, bf16 {decided.bf16} "
        f"(NVLink multicast on every rank: {bool(supported.item())}, nodes: {num_nodes})",
    )
    return decided


def choose_stagger_seeds(
    stagger_seeds: bool | None,
    all_reduce: GradientAllReduce,
    world_size: int,
    num_seeds: int,
    serial_seeds: bool,
) -> bool:
    """
    Fill in stagger_seeds when it is left to auto: stagger where the all-reduce is slow next to the step.

    Args:
        stagger_seeds: the configured stagger_seeds; None for auto
        all_reduce: the job's decided gradient all-reduce
        world_size: the job's ranks
        num_seeds: the seeds trained side by side
        serial_seeds: whether the seeds run one after another, which leaves nothing to stagger

    Returns:
        the setting decided; an explicit value always stays
    """
    if stagger_seeds is not None:
        return stagger_seeds
    return world_size > 1 and num_seeds > 1 and not serial_seeds and not all_reduce.symmetric_memory
