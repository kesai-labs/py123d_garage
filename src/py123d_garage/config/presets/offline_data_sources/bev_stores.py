# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""The PAI-AV, NuRec and nuPlan sources of the BEV stores, which every BEV policy reads, one set per camera setting."""

from __future__ import annotations

from dataclasses import replace

from py123d_garage.api.abstract_offline_data_source_config import OfflineTrainingDataSourceConfig
from py123d_garage.config.presets.offline_data_sources.nuplan import nuplan_train, nuplan_val
from py123d_garage.config.presets.offline_data_sources.nurec import nurec_other, nurec_train
from py123d_garage.config.presets.offline_data_sources.physical_ai_av import (
    physical_ai_av_test,
    physical_ai_av_train,
    physical_ai_av_val,
)
from py123d_garage.config.schema.policy.base_bev_config import BevPolicyConfig
from py123d_garage.py123d_help.misc import FRONT_CAMERAS


def bev_store_prefix(num_views: int, num_past_frames: int) -> str:
    """
    The name prefix of the stores of one camera setting.

    Args:
        num_views: camera views side by side.
        num_past_frames: past camera frames above the current one.

    Returns:
        bev_ for the front center camera and one past frame, the setting the first stores were built for, with the
        other settings named after it.
    """
    views = "" if num_views == 1 else "three_cameras_"
    past_frames = "" if num_past_frames == 1 else f"past_frames_{num_past_frames}_"
    return f"bev_{views}{past_frames}"


def bev_store_sources(
    policy_config: BevPolicyConfig,
    num_views: int,
    num_past_frames: int,
    min_remaining_route_m: float,
    kedec: bool = False,
) -> list[OfflineTrainingDataSourceConfig]:
    """
    The sources of the BEV stores of one camera setting.

    Args:
        policy_config: the policy, with num_past_frames past frames; its cameras are not read.
        num_views: camera views side by side.
        num_past_frames: past camera frames above the current one.
        min_remaining_route_m: route an anchor must have left.
        kedec: read PAI-AV and nuPlan from their kedec conversion (AV1 cameras) instead of the JPEG one.

    Returns:
        the sources.
    """
    # The sources are declared with all three front cameras, like the cache build, so every camera setting has the
    # same anchors; the past frames set how much history an anchor needs.
    declared = replace(policy_config, camera_config=replace(policy_config.camera_config, input_cameras=FRONT_CAMERAS))
    prefix = bev_store_prefix(num_views, num_past_frames)
    sources = [
        physical_ai_av_train(
            declared,
            cache_store=f"{prefix}physical_ai_av_train_uniform_sparse_2s",
            timestamp_threshold_s=2.0,
        ),
        physical_ai_av_val(
            declared,
            cache_store=f"{prefix}physical_ai_av_val_uniform_sparse_2s",
            timestamp_threshold_s=2.0,
        ),
        physical_ai_av_test(
            declared,
            cache_store=f"{prefix}physical_ai_av_test_uniform_sparse_2s",
            timestamp_threshold_s=2.0,
        ),
        nurec_train(declared, cache_store=f"{prefix}nurec_train", timestamp_threshold_s=None),
        nurec_other(declared, cache_store=f"{prefix}nurec_other", timestamp_threshold_s=None),
        nuplan_train(declared, cache_store=f"{prefix}nuplan_train_sparse_200ms", timestamp_threshold_s=0.2),
        nuplan_val(declared, cache_store=f"{prefix}nuplan_val_sparse_200ms", timestamp_threshold_s=0.2),
    ]
    if kedec:
        sources = [
            replace(source, data_root=_kedec_root(source.data_root), cache_root=_kedec_root(source.cache_root))
            for source in sources
        ]
    return [
        replace(
            source,
            garage_scene_filter=replace(source.garage_scene_filter, min_remaining_route_m=min_remaining_route_m),
        )
        for source in sources
    ]


def _kedec_root(root: str) -> str:
    """
    The kedec twin of a PAI-AV or nuPlan root, which lives next to the JPEG one; other roots stay.

    Args:
        root: a data or cache root.

    Returns:
        the root in the kedec dataset dir.
    """
    for dataset in ("physical-ai-av", "nuplan"):
        root = root.replace(f"/{dataset}/", f"/{dataset}_kedec/")
    return root
