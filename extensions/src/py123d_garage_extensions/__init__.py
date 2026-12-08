# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""
Faster kernels for the kernelizable functions of py123d_garage: custom torch, Triton and CUDA, compiled at install
time against the installed torch.

The training calls prepare once with use_extensions on; every kernel that passes its check on the real batches then
runs where it supports a call, and native torch runs everywhere else. Nothing here ever ends a run: a family that
does not import, a CUDA build the GPU cannot run, a kernel that raises or differs from torch are all skipped and
reported in <run dir>/extensions_report.json.
"""

from __future__ import annotations

import importlib
import logging

from py123d_garage.common.runtime_typing import import_unwrapped
from py123d_garage_extensions.registry import FAILED_FAMILIES, KERNELS, kernel, prepare

LOG = logging.getLogger(__name__)

# The compiled CUDA ops; without them the CUDA families fail to import and only the Triton and torch kernels run.
try:
    importlib.import_module("py123d_garage_extensions._C")
except ImportError as _error:
    FAILED_FAMILIES["_C"] = (
        f"the CUDA ops do not load: {_error}; rebuild with pip install --no-build-isolation ./extensions"
    )
    LOG.warning(f"Extensions: {FAILED_FAMILIES['_C']}")

# The kernel families, each registering its kernels on import.
_FAMILIES = (
    "py123d_garage_extensions.adamw",
    "py123d_garage_extensions.linear_assignment",
    "py123d_garage_extensions.photometric",
    "py123d_garage_extensions.base_bev.adaptive_norm",
    "py123d_garage_extensions.base_bev.planner",
    "py123d_garage_extensions.base_bev.upsample",
    "py123d_garage_extensions.bevformer.deformable",
    "py123d_garage_extensions.transfuser.fusion",
    "py123d_garage_extensions.transfuser.custom_torch",
)


def _import_family(name: str) -> None:
    """
    Import one kernel family, which registers its kernels; a family that fails is reported and skipped.

    The import runs with the jaxtyping runtime hook paused: the hook wraps every function of the module, a Triton
    kernel wrapped that way loses its module globals, and `tl` and the `Tensor` annotations stop resolving.

    Args:
        name: the family's module
    """
    try:
        import_unwrapped(name)
    except Exception as error:
        FAILED_FAMILIES[name] = f"{type(error).__name__}: {error}"
        LOG.warning(f"Extensions: the kernel family {name} does not import, its kernels are off: {error}")


for _family in _FAMILIES:
    _import_family(_family)


__all__ = ["FAILED_FAMILIES", "KERNELS", "kernel", "prepare"]
