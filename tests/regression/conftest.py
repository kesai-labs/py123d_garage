# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI
"""Every regression test is slow: the default run (`-m "not slow"`) leaves them out; `pytest tests/regression -m slow` runs them."""

from __future__ import annotations

from pathlib import Path

import pytest

_REGRESSION_ROOT = Path(__file__).parent


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Mark the tests under tests/regression slow, before the marker selection runs."""
    for item in items:
        if item.path.is_relative_to(_REGRESSION_ROOT):
            item.add_marker(pytest.mark.slow)
