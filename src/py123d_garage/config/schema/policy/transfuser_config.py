# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

from __future__ import annotations

from dataclasses import dataclass, field

from py123d.datatypes import LidarID
from typing_extensions import override

from py123d_garage.config.schema.policy.base_bev_config import BaseBevEncoderConfig, BevPolicyConfig
from py123d_garage.py123d_help.misc.constants import INPUT_LIDARS
from py123d_garage.py123d_help.scene_readers import past_offsets_us


@dataclass
class BevEncoderConfig(BaseBevEncoderConfig):
    """Image and LiDAR encoders and the GPT fusion layers."""

    # timm model name of the image encoder.
    vision_encoder_architecture: str = "resnet34"
    # timm model name of the LiDAR encoder.
    lidar_encoder_architecture: str = "resnet34"
    # Replace the LiDAR raster with a positional-encoding grid, which makes the model camera-only.
    latent: bool = False
    # One BEV per camera frame instead of one for all frames (StreamingBevEncoder only): every fusion stage fuses each
    # frame's BEV with that frame's image tokens alone, then lets all frames' BEVs attend to each other.
    bev_per_frame: bool = False
    # "module:Class" path of the BEV encoder; the class takes (config, vision_encoder_pretrained).
    bev_encoder_target: str = "py123d_garage.policy.transfuser.bev_encoder:BevEncoder"

    # --- GPT fusion transformers ---
    # MLP expansion factor of each transformer block.
    block_exp: int = 4
    # Transformer layers per fusion stage.
    n_layer: int = 2
    # One value for each of the four fusion stages; None uses n_layer for all.
    n_layer_per_stage: list[int] | None = None
    # Attention heads per transformer layer.
    n_head: int = 4
    # One value for each of the four fusion stages; None uses n_head for all.
    n_head_per_stage: list[int] | None = None
    # Dropout on the token embeddings.
    embd_pdrop: float = 0.1
    # Dropout on the residual branches.
    resid_pdrop: float = 0.1
    # Dropout on the attention weights.
    attn_pdrop: float = 0.1
    # Add to every image token that enters a fusion transformer an embedding of the ray its pixels see and of its
    # camera's position in the BEV frame (zero at the start), so the fusion knows where each token looks with any camera
    # rig and in a rotate-shifted frame.
    camera_ray_embedding: bool = False
    # Mean of the normal init of the linear layers.
    gpt_linear_layer_init_mean: float = 0.0
    # Std of the normal init of the linear layers.
    gpt_linear_layer_init_std: float = 0.02
    # Initial weight of the LayerNorms.
    gpt_layer_norm_init_weight: float = 1.0


@dataclass
class TransfuserConfig(BevPolicyConfig):
    """TransFuser architecture, auxiliary heads and network inputs."""

    # Image and LiDAR encoders and the GPT fusion layers.
    bev_encoder_config: BevEncoderConfig = field(default_factory=BevEncoderConfig)

    @property
    @override
    def required_lidars(self) -> dict[str, list[LidarID]]:
        """The input LiDARs of each dataset; none in latent mode."""
        if self.bev_encoder_config.latent:
            return {}
        return INPUT_LIDARS

    @property
    @override
    def has_motion_cues(self) -> bool:
        """Whether the input has past LiDAR sweeps, or past camera rows in latent mode."""
        if self.bev_encoder_config.latent:
            return bool(self.camera_config.past_camera_offset_us)
        return bool(past_offsets_us(self.lidar_config.lidar_horizon_us, self.lidar_config.lidar_interval_us))
