# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI
"""Start cuBLAS before a test records a CUDA graph, as the training step's warm-up passes do."""

from __future__ import annotations

import torch


def warm_up_cublas(stream: torch.cuda.Stream) -> None:
    """
    Run a float and a bfloat16 matmul and a dot product on the stream a graph will be recorded on.

    cuBLAS cannot start up inside a capture; whether an earlier test in the process started it depends on the test order,
    which pytest-xdist changes.

    Args:
        stream: the capture stream.
    """
    with torch.cuda.stream(stream):
        warm_up = torch.ones(2, 2, device="cuda")
        _ = torch.dot(warm_up[0], warm_up[0]) + (warm_up @ warm_up).bfloat16() @ warm_up.bfloat16()
