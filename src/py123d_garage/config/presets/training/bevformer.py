# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""
The BEVFormer recipe on the latent TransFuser recipe's sources, from the BEV store every BEV policy reads: its BEV
labels reach past the BEV grid and it keeps every box as a list, so a training can see a sample from a moved ego frame.
The store is built with its own plan (cache), without planning labels; the training filters the anchors when it reads
the store.
"""

from __future__ import annotations

from dataclasses import replace

from py123d_garage.config.presets.offline_data_sources.bev_stores import bev_store_sources
from py123d_garage.config.presets.policy.bevformer import bevformer
from py123d_garage.config.schema.policy.bevformer_config import BevformerConfig
from py123d_garage.config.schema.policy.policy_config import PolicyConfig
from py123d_garage.config.schema.training.training_config import (
    LrMultiplierConfig,
    LrScheduleConfig,
    LrWarmupConfig,
    MuonConfig,
    OptimizerConfig,
    TrainingConfig,
)

# The route an anchor must have left: the far target point lies 80 m ahead on it.
MIN_REMAINING_ROUTE_M = 80.0
# Three seeds train side by side, each on its own third of the data per epoch, so 3 epochs are one pass over the data.
EPOCHS_PER_SUPER_EPOCH = 3
# The one run: perception epochs with the planning decoder on detached BEV features, joint epochs after the planning
# decoder's restart, then conditional epochs with the BEV encoder and the perception heads frozen; 15, 15 and 5 passes.
PERCEPTION_EPOCHS = 15 * EPOCHS_PER_SUPER_EPOCH
JOINT_EPOCHS = 15 * EPOCHS_PER_SUPER_EPOCH
CONDITIONAL_EPOCHS = 5 * EPOCHS_PER_SUPER_EPOCH
# Linear warmups that open the perception and joint cycles, then a half cosine down to 0 over the rest of each cycle.
UNCONDITIONAL_WARMUP_EPOCHS = 0.05 * PERCEPTION_EPOCHS
# The conditional epochs: a linear warmup, then the peak rate, then a half cosine down to 0 over the last epochs.
CONDITIONAL_WARMUP_EPOCHS = 0.75
CONDITIONAL_DECAY_EPOCHS = 3.0
# Where the route's target points of the conditional epochs lie; each is dropped with this chance, so 75 % of the
# samples get none.
TARGET_POINT_DISTANCES_M = [60.0, 80.0]
TARGET_POINT_DROPOUT_PROBABILITY = 0.75 ** (1 / len(TARGET_POINT_DISTANCES_M))
# Training noise of the target points: one sideways shift per sample for both, uniform within this bound, and a slide
# along the route for each, uniform within this bound.
TARGET_POINT_LATERAL_NOISE_MAX_M = 1.0
TARGET_POINT_LONGITUDINAL_NOISE_MAX_M = 10.0
# Share of the conditional epochs' samples seen from a shifted and turned ego frame, with labels that lead back.
CAMERA_ROTATE_SHIFT_PROBABILITY = 0.5
# The policy every BEVFormer training builds.
POLICY_TARGET = "py123d_garage.policy.bevformer.bevformer_policy:BevformerPolicy"


def cache(*, num_views: int = 1, num_past_frames: int = 1, kedec: bool = True) -> TrainingConfig:
    """
    The plan of the store build: the policy without the planning decoder, on the sources as they are declared.

    Args:
        num_views: camera views side by side, see multi_views.
        num_past_frames: past camera frames 1 s apart above the current one, see camera_history.
        kedec: read PAI-AV and nuPlan from their kedec conversion (AV1 cameras).

    Returns:
        the plan.
    """
    architecture = bevformer(num_views=num_views, num_past_frames=num_past_frames)
    architecture = replace(
        architecture,
        planning_config=replace(architecture.planning_config, use_planning_decoder=False),
    )
    return TrainingConfig(
        offline_data_sources=bev_store_sources(architecture, num_views, num_past_frames, MIN_REMAINING_ROUTE_M, kedec),
        policy_config=PolicyConfig(
            bevformer_config=architecture,
            target=POLICY_TARGET,
        ),
    )


def _architecture(num_views: int, num_past_frames: int) -> BevformerConfig:
    """
    The policy of the whole trainings.

    The planning decoder restarts after the perception epochs. The perception and joint epochs drop the target points;
    from the conditional epochs on the BEV encoder and the perception heads are frozen, the planner sees target points
    60 and 80 m ahead, shifted and slid, on a quarter of the samples, and half of the samples are seen from a shifted
    and turned ego frame.

    Args:
        num_views: camera views side by side.
        num_past_frames: past camera frames above the current one.

    Returns:
        the policy config.
    """
    architecture = bevformer(num_views=num_views, num_past_frames=num_past_frames)
    unconditional_epochs = PERCEPTION_EPOCHS + JOINT_EPOCHS
    return replace(
        architecture,
        required_target_point_distances_m=TARGET_POINT_DISTANCES_M,
        target_point_longitudinal_noise_max_m=TARGET_POINT_LONGITUDINAL_NOISE_MAX_M,
        planning_conditioning_config=replace(
            architecture.planning_conditioning_config,
            unconditional_epochs=unconditional_epochs,
            target_point_dropout_probability=TARGET_POINT_DROPOUT_PROBABILITY,
            target_point_lateral_noise_max_m=TARGET_POINT_LATERAL_NOISE_MAX_M,
            target_point_lateral_noise_correlated=True,
        ),
        camera_rotate_shift_probability=CAMERA_ROTATE_SHIFT_PROBABILITY,
        camera_rotate_shift_after_epochs=unconditional_epochs,
        planning_config=replace(architecture.planning_config, restart_epoch=PERCEPTION_EPOCHS),
        bev_encoder_config=replace(
            architecture.bev_encoder_config,
            freeze_bev_encoder_after_epochs=unconditional_epochs,
        ),
        freeze_perception_heads_after_epochs=unconditional_epochs,
    )


def _lr_schedule(conditional_cycles: list[tuple[int, float]]) -> LrScheduleConfig:
    """
    The learning rate of the one run: a warmup and a cosine cycle for the perception epochs, the same for the joint
    epochs, then the conditional epochs in cycles of their own with one warmup at their start.

    Args:
        conditional_cycles: per cycle of the conditional epochs, its epochs and the epochs at its end its half cosine
            takes; together they make CONDITIONAL_EPOCHS.

    Returns:
        the schedule.
    """
    if sum(epochs for epochs, _ in conditional_cycles) != CONDITIONAL_EPOCHS:
        raise ValueError(f"conditional cycles {conditional_cycles} must make {CONDITIONAL_EPOCHS} epochs")
    unconditional_decay_epochs = PERCEPTION_EPOCHS - UNCONDITIONAL_WARMUP_EPOCHS
    return LrScheduleConfig(
        cycle_epochs=[PERCEPTION_EPOCHS, JOINT_EPOCHS, *(epochs for epochs, _ in conditional_cycles)],
        decay_epochs=[
            unconditional_decay_epochs,
            JOINT_EPOCHS - UNCONDITIONAL_WARMUP_EPOCHS,
            *(decay_epochs for _, decay_epochs in conditional_cycles),
        ],
        warmups=[
            LrWarmupConfig(start_epoch=0.0, epochs=UNCONDITIONAL_WARMUP_EPOCHS),
            LrWarmupConfig(start_epoch=float(PERCEPTION_EPOCHS), epochs=UNCONDITIONAL_WARMUP_EPOCHS),
            LrWarmupConfig(start_epoch=float(PERCEPTION_EPOCHS + JOINT_EPOCHS), epochs=CONDITIONAL_WARMUP_EPOCHS),
        ],
    )


def _checkpoint_epochs(conditional_cycles: list[tuple[int, float]]) -> list[int]:
    """
    The last epoch of every cycle of _lr_schedule.

    Args:
        conditional_cycles: as for _lr_schedule.

    Returns:
        the epochs, counted from 0.
    """
    cycle_ends = [PERCEPTION_EPOCHS, PERCEPTION_EPOCHS + JOINT_EPOCHS]
    for epochs, _ in conditional_cycles:
        cycle_ends.append(cycle_ends[-1] + epochs)
    return [end - 1 for end in cycle_ends]


def _vit(
    vision_encoder_architecture: str,
    num_blocks: int,
    last_block_multiplier: float,
    layer_decay: float,
    drop_path_rate: float,
    num_views: int,
    num_past_frames: int,
    kedec: bool,
    conditional_cycles: list[tuple[int, float]],
) -> TrainingConfig:
    """
    The whole training with a DINOv2 ViT as the image encoder, in one run of 45 + 45 + 15 epochs (15 + 15 + 5 passes
    over the data).

    For the first 45 epochs the planning decoder trains on detached BEV features, so the BEV encoder learns from the
    perception losses alone. Then the planning decoder restarts with fresh weights, the learning rate warms up again
    and the whole model trains for 45 more epochs, still without target points. For the last 15 epochs the BEV encoder
    and the perception heads are frozen and the planner trains on in learning-rate cycles of their own, with target
    points 60 and 80 m ahead, dropped for three quarters of the samples, and half of the samples seen from a shifted and
    turned ego frame.

    Args:
        vision_encoder_architecture: timm model name of the ViT.
        num_blocks: its transformer blocks; four evenly spaced ones are tapped, the last one among them (blocks 2, 5,
            8 and 11 of 12).
        last_block_multiplier: learning-rate factor of the ViT's last block.
        layer_decay: learning-rate factor from each block to the one before it, and from the first block to the
            embeddings; 1 trains the whole ViT at last_block_multiplier.
        drop_path_rate: stochastic depth of the ViT's last block, timm's linear ramp from 0 at the first.
        num_views: camera views side by side, see multi_views.
        num_past_frames: past camera frames 1 s apart above the current one, see camera_history.
        kedec: read PAI-AV and nuPlan from their kedec conversion (AV1 cameras).
        conditional_cycles: the learning-rate cycles of the last 15 epochs, see _lr_schedule.

    Returns:
        the training.
    """
    architecture = _architecture(num_views, num_past_frames)
    architecture = replace(
        architecture,
        bev_encoder_config=replace(
            architecture.bev_encoder_config,
            vision_encoder_architecture=vision_encoder_architecture,
            vision_encoder_feature_indices=[num_blocks * (tap + 1) // 4 - 1 for tap in range(4)],
            vision_encoder_kwargs={
                **architecture.bev_encoder_config.vision_encoder_kwargs,
                "drop_path_rate": drop_path_rate,
            },
        ),
    )
    vision_encoder = "bev_encoder.vision_encoder"
    layer_multipliers = [
        LrMultiplierConfig(vision_encoder, round(last_block_multiplier * layer_decay**num_blocks, 5)),
        *(
            LrMultiplierConfig(
                f"{vision_encoder}.model.blocks.{block}",
                round(last_block_multiplier * layer_decay ** (num_blocks - 1 - block), 5),
            )
            for block in range(num_blocks)
        ),
    ]
    return TrainingConfig(
        offline_data_sources=bev_store_sources(architecture, num_views, num_past_frames, MIN_REMAINING_ROUTE_M, kedec),
        policy_config=PolicyConfig(
            bevformer_config=architecture,
            target=POLICY_TARGET,
        ),
        lr_schedule_config=_lr_schedule(conditional_cycles),
        epochs_to_keep_checkpoints_for=_checkpoint_epochs(conditional_cycles),
        optimizer_config=OptimizerConfig(
            lr_multipliers=layer_multipliers,
            # Muon for the decayed matrices outside the pretrained image encoder, AdamW for the rest.
            muon=MuonConfig(enabled=True, exclude=[vision_encoder]),
        ),
        initial_weights_strict=False,
        cudnn_attention=False,
    )


def vit_s(*, num_views: int = 1, num_past_frames: int = 1, kedec: bool = True) -> TrainingConfig:
    """The training with DINOv2 ViT-S/14 with registers, dinov2_vits14_reg (12 blocks), as the image encoder."""
    return _vit(
        "vit_small_patch14_reg4_dinov2.lvd142m",
        num_blocks=12,
        last_block_multiplier=0.1,
        layer_decay=1.0,
        drop_path_rate=0.0,
        num_views=num_views,
        num_past_frames=num_past_frames,
        kedec=kedec,
        conditional_cycles=[(CONDITIONAL_EPOCHS, CONDITIONAL_DECAY_EPOCHS)],
    )


def vit_b(*, num_views: int = 1, num_past_frames: int = 1, kedec: bool = True) -> TrainingConfig:
    """The training with DINOv2 ViT-B/14 with registers, dinov2_vitb14_reg (12 blocks), as the image encoder."""
    return _vit(
        "vit_base_patch14_reg4_dinov2.lvd142m",
        num_blocks=12,
        last_block_multiplier=0.1,
        layer_decay=1.0,
        drop_path_rate=0.0,
        num_views=num_views,
        num_past_frames=num_past_frames,
        kedec=kedec,
        conditional_cycles=[(CONDITIONAL_EPOCHS, CONDITIONAL_DECAY_EPOCHS)],
    )


def vit_l(*, num_views: int = 1, num_past_frames: int = 1, kedec: bool = True) -> TrainingConfig:
    """The training with DINOv2 ViT-L/14 with registers, dinov2_vitl14_reg (24 blocks), as the image encoder."""
    return _vit(
        "vit_large_patch14_reg4_dinov2.lvd142m",
        num_blocks=24,
        last_block_multiplier=0.1,
        layer_decay=1.0,
        drop_path_rate=0.0,
        num_views=num_views,
        num_past_frames=num_past_frames,
        kedec=kedec,
        conditional_cycles=[(CONDITIONAL_EPOCHS, CONDITIONAL_DECAY_EPOCHS)],
    )


def resnet34(*, num_views: int = 1, num_past_frames: int = 1, kedec: bool = True) -> TrainingConfig:
    """
    The whole training with an ImageNet ResNet-34 as the image encoder, in one run of 45 + 45 + 15 epochs.

    The BEV queries sample the encoder's four stages as they are, strides 4 to 32, so the simple feature pyramid is
    off. The epochs are the ViT trainings': 45 perception epochs, the planning decoder's restart and 45 joint epochs
    without target points, then 15 conditional epochs with the BEV encoder and the perception heads frozen.

    Args:
        num_views: camera views side by side, see multi_views.
        num_past_frames: past camera frames 1 s apart above the current one, see camera_history.
        kedec: read PAI-AV and nuPlan from their kedec conversion (AV1 cameras).

    Returns:
        the training.
    """
    architecture = _architecture(num_views, num_past_frames)
    architecture = replace(
        architecture,
        bev_encoder_config=replace(
            architecture.bev_encoder_config,
            vision_encoder_architecture="resnet34",
            vision_encoder_feature_indices=[1, 2, 3, 4],
            vision_encoder_kwargs={},
            vision_encoder_input_size=None,
            image_simple_feature_pyramid=False,  # ResNet34 comes with its own feature pyramid, so the simple one is off.
        ),
    )
    return TrainingConfig(
        offline_data_sources=bev_store_sources(architecture, num_views, num_past_frames, MIN_REMAINING_ROUTE_M, kedec),
        policy_config=PolicyConfig(
            bevformer_config=architecture,
            target=POLICY_TARGET,
        ),
        lr_schedule_config=_lr_schedule([(CONDITIONAL_EPOCHS, CONDITIONAL_DECAY_EPOCHS)]),
        epochs_to_keep_checkpoints_for=_checkpoint_epochs([(CONDITIONAL_EPOCHS, CONDITIONAL_DECAY_EPOCHS)]),
        # The image encoder trains at the full learning rate.
        optimizer_config=OptimizerConfig(
            # Muon for the decayed matrices outside the pretrained image encoder, AdamW for the rest.
            muon=MuonConfig(enabled=True, exclude=["bev_encoder.vision_encoder"]),
        ),
        # Starting weights of another recipe may lack heads or bring more.
        initial_weights_strict=False,
        # cuDNN's attention dropout over the BEV queries of both frames draws more random numbers than a recorded
        # step can hold; flash attention draws far fewer.
        cudnn_attention=False,
    )
