# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

from __future__ import annotations

from functools import cache
from importlib.resources import files
from typing import cast

import jaxtyping as jt
import numpy as np
import numpy.typing as npt
import yaml
from py123d.api.scene.scene_filter import AnchorFilterContext


@cache
def _packaged_ids(asset_name: str) -> frozenset[str]:
    """
    Reads a packaged id list.

    Args:
        asset_name: the yaml file under scene_filters/assets.

    Returns:
        the ids.
    """
    text = (files("py123d_garage.py123d_help.scene_filters") / "assets" / asset_name).read_text()
    return frozenset(cast("list[str]", yaml.safe_load(text)))


def is_not_nurec_clip(context: AnchorFilterContext) -> jt.Bool[npt.NDArray[np.bool_], " num_anchors"]:
    """
    Whether each candidate scene belongs to a log NuRec does not reconstruct.

    The AlpaSim nurec suite drives the real clips of these names, so training on them contaminates its scores.

    Args:
        context: the log's candidate anchors.

    Returns:
        all True when the log name is outside the packaged NuRec clip list, all False otherwise.
    """
    keep = context.log_dir.name not in _packaged_ids("nurec_log_ids.yaml")
    return np.full(len(context.anchors), keep, dtype=np.bool_)
