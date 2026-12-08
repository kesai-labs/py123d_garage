# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""A Python preset as plain values for Hydra, and a training plan densified into a cache plan."""

from __future__ import annotations

import ast
import inspect
import typing
from typing import Any, TypeVar, cast

from beartype.door import is_bearable
from omegaconf import DictConfig, OmegaConf

from py123d_garage.common.config_help.config_handling import complete, composed_values, replay_values
from py123d_garage.common.config_help.import_string import import_string

T = TypeVar("T")

_PLAN_KEY = "plan"


def preset_arguments(target: str) -> tuple[str, dict[str, Any]]:
    """
    Splits a preset call into the factory's path and its keyword arguments.

    Args:
        target: module:function, or module:function(name=value, ...) with literal values (numbers, booleans,
            strings, None, and lists, tuples and dicts of them).

    Returns:
        the module:function path and the keyword arguments.

    Raises:
        ValueError: when the arguments are not keyword arguments of literal values.
    """
    path, parenthesis, arguments = target.partition("(")
    if not parenthesis:
        return target.strip(), {}
    try:
        call = ast.parse(f"_({arguments}", mode="eval").body
    except SyntaxError as error:
        raise ValueError(f"preset {target!r}: the arguments are not a call's, {error.msg}") from error
    assert isinstance(call, ast.Call)
    if call.args or any(keyword.arg is None for keyword in call.keywords):
        raise ValueError(f"preset {target!r}: only name=value arguments are allowed")
    values: dict[str, Any] = {}
    for keyword in call.keywords:
        assert keyword.arg is not None
        try:
            values[keyword.arg] = ast.literal_eval(keyword.value)
        except ValueError as error:
            raise ValueError(
                f"preset {target!r}: {keyword.arg}={ast.unparse(keyword.value)} is not a literal value",
            ) from error
    return path.strip(), values


def call_preset(target: str) -> Any:
    """
    Calls a preset factory, with the keyword arguments the target spells, checked against its signature and types.

    Args:
        target: module:function, or module:function(name=value, ...).

    Returns:
        what the factory builds.

    Raises:
        TypeError: when an argument is not a parameter of the factory or does not fit its type.
    """
    path, arguments = preset_arguments(target)
    factory = import_string(path)
    signature = inspect.signature(factory)
    try:
        signature.bind(**arguments)
    except TypeError as error:
        raise TypeError(f"preset {target!r}: {error}; the factory takes {signature}") from error
    hints = typing.get_type_hints(factory)
    for name, value in arguments.items():
        if name in hints and not is_bearable(value, hints[name]):
            raise TypeError(f"preset {target!r}: {name}={value!r} is not a {hints[name]}")
    return factory(**arguments)


def preset_values(target: str) -> dict[str, Any]:
    """
    Calls a preset factory and converts what it builds to plain values.

    Args:
        target: module:function, or module:function(name=value, ...) with literal keyword arguments.

    Returns:
        the built config as plain values, interpolations unresolved.
    """
    return cast("dict[str, Any]", OmegaConf.to_container(OmegaConf.structured(call_preset(target)), resolve=False))


def finalize_cache(cfg: DictConfig, config_class: type[T]) -> T:
    """
    Builds the cache config, its policy and sources taken from the training plan under the plan key.

    Args:
        cfg: the config Hydra composed.
        config_class: the cache config dataclass.

    Returns:
        the cache config dataclass.
    """
    values = composed_values(cfg)
    plan = cast("dict[str, Any] | None", values.pop(_PLAN_KEY, None))
    if plan is None:
        raise ValueError(
            "caching requires the training plan whose stores it builds: "
            "training@plan=<name> naming a yaml preset, or training@plan=<module:function> naming a Python one.",
        )
    sources = cast("list[dict[str, Any]]", plan["offline_data_sources"])
    if values["build_dense_cache"]:
        for source in sources:
            source["garage_scene_filter"]["timestamp_threshold_s"] = None
    values["policy_config"] = plan["policy_config"]
    values["offline_data_sources"] = sources
    merged = cast("DictConfig", OmegaConf.structured(config_class))
    replay_values(merged, values)
    return complete(merged, config_class)
