# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""Hands the training over to the optional py123d_garage_extensions package, which never stops a run."""

from __future__ import annotations

import importlib
import logging
from collections.abc import Callable
from pathlib import Path
from typing import cast

from torch import nn

from py123d_garage.common.kernelizable import reset_replacements

# What py123d_garage_extensions.prepare takes: the eager step runner and the report dir.
Prepare = Callable[[Callable[[], None], Path | None, nn.Module], None]

LOG = logging.getLogger(__name__)


def prepare_extensions(
    use_extensions: bool,
    policy: nn.Module,
    run_step: Callable[[], None],
    report_dir: Path | None,
) -> None:
    """
    Let the extension package replace the kernelizable functions it has faster kernels for.

    The package runs one eager training step through run_step, tries each kernel against its native function on the
    real arguments there and keeps only the kernels that pass. Without the package, or on any error, every function
    stays native and the training goes on.

    Args:
        use_extensions: the training config's switch
        policy: the policy the step runs; the package leaves it as it was
        run_step: runs one eager forward and backward of the policy on a real batch
        report_dir: where the package writes its report; None writes none
    """
    if not use_extensions:
        return
    try:
        # An optional package: a plain import would be a static dependency the type checker cannot resolve.
        prepare = cast(Prepare, importlib.import_module("py123d_garage_extensions").prepare)
    except ImportError as error:
        LOG.warning(f"Extensions: not installed ({error}), every kernelizable function runs native torch")
        return
    try:
        prepare(run_step, report_dir, policy)
    except Exception:
        LOG.exception("Extensions: preparing them failed, every kernelizable function runs native torch")
        reset_replacements()
