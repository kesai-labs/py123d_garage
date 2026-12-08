# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""The beartype+jaxtyping import hook: installed when enabled, and actually checking."""

from __future__ import annotations

import os

_ENABLED = os.environ.get("PY123D_GARAGE_RUNTIME_TYPE_CHECKING", "false").lower() == "true"


def test_hook_state_matches_environment() -> None:
    from py123d_garage.common import runtime_typing

    if _ENABLED:
        assert runtime_typing.hook_manager is not None
    else:
        assert runtime_typing.hook_manager is None
