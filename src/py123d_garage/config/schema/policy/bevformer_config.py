# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from py123d.datatypes import LidarID
from typing_extensions import override

from py123d_garage.config.schema.policy.base_bev_config import BaseBevEncoderConfig, BevPolicyConfig


@dataclass
class BevEncoderConfig(BaseBevEncoderConfig):
    """Image encoder and the BEVFormer encoder."""

    # timm model name of the image encoder: DINOv2 ViT-S/14 with registers by default.
    vision_encoder_architecture: str = "vit_small_patch14_reg4_dinov2.lvd142m"
    # timm feature levels of the image encoder: the blocks of a ViT that are tapped, or 1 to 4 for strides 4 to 32 on a
    # ResNet. Without image_simple_feature_pyramid the BEV queries sample each level as it is.
    vision_encoder_feature_indices: list[int] = field(default_factory=lambda: [11])
    # Apply a ViT's pretrained final norm to the tapped levels; timm's features_only, the default, drops it.
    vision_encoder_final_norm: bool = False
    # Extra timm.create_model arguments of the image encoder, e.g. {img_size: [252, 350]} for a ViT.
    vision_encoder_kwargs: dict[str, Any] = field(default_factory=lambda: {"img_size": [252, 350]})
    # Height and width every tile is resized to before the image encoder, e.g. whole ViT patches; null keeps the tile.
    # The levels still span the whole tile, so the queries' normalized image locations stay exact.
    vision_encoder_input_size: list[int] | None = field(default_factory=lambda: [252, 350])
    # Build the levels the BEV queries sample from one feature map as ViTDet's simple feature pyramid: the map 4x and
    # 2x up by transposed convolutions, itself, and 2x down by max pooling (strides 3.5 to 28 on a 14 px ViT, as a
    # ResNet's 4 to 32). With several vision_encoder_feature_indices entries, which must share one width and resolution
    # as a ViT's blocks do, the tapped maps are concatenated and a 1x1 convolution merges them into that one map first.
    image_simple_feature_pyramid: bool = True
    # Round the pyramid's coarsest level up, so an odd ViT grid keeps its last row or column (18 x 25 gives 9 x 13).
    # False, the default, rounds down (9 x 12).
    image_pyramid_ceil_pool: bool = False
    # A GroupNorm after each image level's 1x1 projection. False leaves the projection alone, for an encoder whose
    # levels already come at one scale.
    image_projection_norm: bool = True
    # A 3x3 convolution and a GroupNorm after each image level's projection, as ViTDet has after its up-sampling.
    image_projection_smoothing: bool = False
    # "module:Class" path of the BEV encoder; the class takes (config, vision_encoder_pretrained).
    bev_encoder_target: str = "py123d_garage.policy.bevformer.bev_encoder:BevEncoder"

    # --- BEVFormer encoder ---
    # Width of the BEV queries, the projected image features and the attentions.
    embed_dims: int = 256
    # Standard deviation the cell and frame embeddings start at. They are added to normed queries and keys of std 1:
    # at 0.02 the self-attention tells cells and frames apart only through the images until the embeddings grow, at
    # 0.5 from the first step, but the random start then stays most of the embedding.
    embedding_init_std: float = 0.02
    # Standard deviation the image level embeddings start at, added to every image token of a level after its
    # GroupNorm (tokens of std 1). Deformable DETR's start of 1.0, the default, stays as large as the image content.
    level_embedding_init_std: float = 1.0
    # Standard deviation the BEV queries start at, the start of every cell's token stream. 1.0 is BEVFormer's start:
    # a random code per cell that never moves; a small start lets the first image updates outweigh it.
    bev_query_init_std: float = 1.0
    # Encoder layers, each a spatial cross-attention, a self-attention over all frames and a feed-forward network.
    num_layers: int = 3
    # Heads of the spatial cross-attention's deformable sampling: each samples its own points into embed_dims over
    # this channels. Before the split, num_heads set both attentions.
    deformable_attention_num_heads: int = 8
    # Heads of the self-attention over all frames; its head size is embed_dims over this, so 4 at 256 wide gives the
    # 64-channel heads flash and cuDNN attention run best.
    self_attention_num_heads: int = 8
    # Hidden width of the feed-forward network.
    feedforward_channels: int = 512
    # Dropout in the feed-forward network, on its hidden units and its output, as the original BEVFormer has it.
    feedforward_dropout: float = 0.2
    # Dropout on the outputs of both attentions.
    attention_dropout: float = 0.1
    # Dropout on the self-attention's weights, which keeps cuDNN's attention off (its random numbers do not fit a
    # recorded step); None takes attention_dropout, as before the two were split.
    attention_weight_dropout: float | None = None
    # Samples per head and image level in the spatial cross-attention, split evenly across the pillar heights.
    num_spatial_points: int = 8
    # Where the samples start: all of a query's samples 1 to num_spatial_points cells out, interleaved across the
    # pillar heights, or with this each pillar height's samples 1, 2, ... cells out. The start is where the samples
    # stay: the sampling offsets' bias barely moves in training, so the near start keeps the reach about 3x shorter.
    spatial_points_start_near: bool = False
    # Inside a view that sees a query, the pillar heights behind it or off its image get no attention weight, so the
    # visible heights share the full weight; without it, the default, they keep their share while their samples read
    # zeros.
    mask_unseen_pillar_heights: bool = False
    # Fusion layers in the pre-norm form: each sublayer reads a LayerNorm of the residual stream and the stream ends in
    # a LayerNorm. False, the default, is the original post-norm form: a LayerNorm after each residual sum.
    pre_norm_fusion_layers: bool = False
    # A LayerNorm over each head's queries and keys in the fusion layers' self-attention.
    qk_norm_fusion_layers: bool = False
    # The fusion layers' feed-forward network: "relu", a ReLU network of feedforward_channels, or "swiglu", a SwiGLU of
    # the same parameter count.
    fusion_feedforward_activation: str = "relu"
    # Side length of a BEV query cell.
    bev_cell_size_m: float = 2.0
    # Heights in the ego frame at which each BEV cell is projected into the cameras.
    pillar_heights_m: list[float] = field(default_factory=lambda: [0.0, 1.0, 2.0, 3.0])
    # Channels of the planning-grid BEV the heads and the planning decoder read; 512 are TransFuser's.
    bev_channels: int = 512
    # Activation of the convolutions that take the BEV cells to the planning grid and up again to the BEV heads
    # (down-sampler and top-down path), a module:class path built without arguments.
    activation: str = "torch.nn:ReLU"
    # Norm of the down-sampler's residual blocks and their shortcuts, a module:class path built from the channel count.
    # timm.layers.norm:LayerNorm2d normalizes each cell's channels and needs no batch statistics, so a training on
    # several nodes needs no synchronized ones; torch.nn:BatchNorm2d is the form of the runs before 2026-11-30.
    downsampler_norm: str = "timm.layers.norm:LayerNorm2d"


@dataclass
class BevformerConfig(BevPolicyConfig):
    """BEVFormer architecture, auxiliary heads and network inputs."""

    # Image encoder, BEV queries and the deformable-attention fusion layers.
    bev_encoder_config: BevEncoderConfig = field(default_factory=BevEncoderConfig)

    @property
    @override
    def required_lidars(self) -> dict[str, list[LidarID]]:
        """No LiDAR: the BEV encoder reads the cameras only."""
        return {}

    @property
    @override
    def has_motion_cues(self) -> bool:
        """Whether the input has past camera rows."""
        return bool(self.camera_config.past_camera_offset_us)
