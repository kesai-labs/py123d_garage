# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""
The latent TransFuser recipe on PAI-AV, NuRec and nuPlan, from the BEV store every BEV policy reads. The store is built
with its own plan (cache), without planning labels; the training filters the anchors when it reads the store.
"""

from __future__ import annotations

from dataclasses import replace

from py123d_garage.config.presets.offline_data_sources.bev_stores import bev_store_sources
from py123d_garage.config.presets.policy.latent_transfuser import latent_transfuser
from py123d_garage.config.schema.policy.policy_config import PolicyConfig
from py123d_garage.config.schema.training.training_config import LrScheduleConfig, TrainingConfig

# Only anchors with 32 m of route left. This number is needed for path prediction.
MIN_REMAINING_ROUTE_M = 32.0


def cache(*, num_views: int = 1, num_past_frames: int = 1) -> TrainingConfig:
    """
    The plan of the store build: the policy without the planning decoder, on the sources as they are declared.

    Args:
        num_views: camera views side by side, see multi_views.
        num_past_frames: past camera frames 1 s apart above the current one, see camera_history.

    Returns:
        the plan.
    """
    architecture = latent_transfuser(num_views=num_views, num_past_frames=num_past_frames)
    architecture = replace(
        architecture,
        planning_config=replace(architecture.planning_config, use_planning_decoder=False),
    )
    return TrainingConfig(
        offline_data_sources=bev_store_sources(architecture, num_views, num_past_frames, MIN_REMAINING_ROUTE_M),
        policy_config=PolicyConfig(transfuser_config=architecture),
    )


def resnet34(*, num_views: int = 1, num_past_frames: int = 1) -> TrainingConfig:
    """
    The whole training with ImageNet ResNet-34 encoders, in one run of 5 + 15 epochs and without target points.

    For the first 5 epochs the planning decoder trains on detached BEV features, so the BEV encoder learns from the
    perception losses alone. Then the planning decoder restarts with fresh weights, the learning rate warms up again
    and the whole model trains for 15 more epochs. Three seeds train side by side, so 3 epochs are one pass over the
    data.

    Args:
        num_views: camera views side by side, see multi_views.
        num_past_frames: past camera frames 1 s apart above the current one, see camera_history.

    Returns:
        the training.
    """
    architecture = latent_transfuser(num_views=num_views, num_past_frames=num_past_frames)
    architecture = replace(architecture, required_target_point_distances_m=[])
    architecture = replace(architecture, planning_config=replace(architecture.planning_config, restart_epoch=5))
    return TrainingConfig(
        offline_data_sources=bev_store_sources(architecture, num_views, num_past_frames, MIN_REMAINING_ROUTE_M),
        policy_config=PolicyConfig(transfuser_config=architecture),
        # Two cosine cycles, each with its warmup; the training runs for their total.
        lr_schedule_config=LrScheduleConfig.cosine_cycles([5, 15]),
        # The last epoch of each cycle.
        epochs_to_keep_checkpoints_for=[4, 19],
        # Starting weights of another recipe may lack heads or bring more.
        initial_weights_strict=False,
    )
