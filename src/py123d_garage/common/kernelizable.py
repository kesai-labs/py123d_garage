# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""
Marks the native torch functions an extension package may replace with faster kernels.

Without a replacement the native function runs. py123d_garage_extensions sets the replacement, which itself runs the
native function for every call it declines, so a marked function always computes the same result.
"""

from __future__ import annotations

import contextlib
import functools
from collections.abc import Callable, Iterator
from typing import Any, Generic, ParamSpec, TypeVar

from typing_extensions import override

_Params = ParamSpec("_Params")
_Result = TypeVar("_Result")


class Kernelizable(Generic[_Params, _Result]):
    """A native torch function with an optional replacement that an extension package sets."""

    def __init__(self, native: Callable[_Params, _Result]) -> None:
        """
        Wrap a native torch function.

        Args:
            native: the function, which stays the reference of every replacement
        """
        functools.update_wrapper(self, native)
        self.native = native
        self.replacement: Callable[_Params, _Result] | None = None
        # Run the native function even when a replacement is set (TrainingConfig.native_kernelizables).
        self.keep_native = False

    def __call__(self, *args: _Params.args, **kwargs: _Params.kwargs) -> _Result:
        """
        Run the replacement if one is set, otherwise the native function.

        Args:
            *args: the function's positional arguments
            **kwargs: the function's keyword arguments

        Returns:
            the function's result
        """
        replacement = self.replacement
        if replacement is None or self.keep_native:
            return self.native(*args, **kwargs)
        return replacement(*args, **kwargs)

    @override
    def __repr__(self) -> str:
        """The marked function's qualified name."""
        return f"kernelizable {self.native.__module__}.{self.native.__qualname__}"


# Every marked function, in import order; extensions read it for their coverage report.
KERNELIZABLES: list[Kernelizable[Any, Any]] = []


def kernelizable(native: Callable[_Params, _Result]) -> Kernelizable[_Params, _Result]:
    """
    Mark a native torch function as one an extension package may replace with a faster kernel.

    Args:
        native: the function; it takes its weights as arguments and owns no state

    Returns:
        the marked function, called like the native one
    """
    marked = Kernelizable(native)
    KERNELIZABLES.append(marked)
    return marked


def keep_native(names: list[str]) -> None:
    """
    Make the named marked functions run natively whatever replacement an extension package sets.

    Args:
        names: names of marked functions, e.g. adaptive_norm; each must name one

    Raises:
        ValueError: if a name matches no marked function
    """
    known = {marked.native.__qualname__ for marked in KERNELIZABLES}
    unknown = sorted(set(names) - known)
    if unknown:
        raise ValueError(f"native_kernelizables names no kernelizable function: {unknown}; known: {sorted(known)}")
    for marked in KERNELIZABLES:
        marked.keep_native = marked.native.__qualname__ in names


def reset_replacements() -> None:
    """Drop every replacement, so every marked function runs natively again."""
    for marked in KERNELIZABLES:
        marked.replacement = None


@contextlib.contextmanager
def native_functions() -> Iterator[None]:
    """
    Run every marked function natively inside the block and restore the replacements after it, so forward hooks on the
    modules the native functions call see every call.

    Yields:
        nothing
    """
    replacements = [(marked, marked.replacement) for marked in KERNELIZABLES]
    reset_replacements()
    try:
        yield
    finally:
        for marked, replacement in replacements:
            marked.replacement = replacement
