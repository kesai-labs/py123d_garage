# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI
"""
One thread per pytest-xdist worker: N workers each with N torch threads oversubscribe the cores and run slower than serial.

A test marked compiles runs in a subprocess without the runtime type checking hook, whose checks torch.compile cannot
trace.
"""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from py123d_garage.common import runtime_typing


def pytest_configure(config: pytest.Config) -> None:
    """Pin the thread pools of an xdist worker to one thread; a serial run keeps them."""
    del config
    if "PYTEST_XDIST_WORKER" not in os.environ:
        return
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[name] = "1"
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


@pytest.hookimpl(tryfirst=True)
def pytest_pyfunc_call(pyfuncitem: pytest.Function) -> bool | None:
    """Run a test marked compiles in a subprocess without the runtime type checking hook, when the hook is on."""
    if pyfuncitem.get_closest_marker("compiles") is None or runtime_typing.hook_manager is None:
        return None
    subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-m", "", "-p", "no:cacheprovider", pyfuncitem.nodeid],
        check=True,
        cwd=pyfuncitem.config.rootpath,
        env=os.environ | {"PY123D_GARAGE_RUNTIME_TYPE_CHECKING": "false"},
    )
    return True
