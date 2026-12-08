# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI
# Adapted from dmholtz/bevad (MIT).

"""
BEVFormer BEV encoder: a timm image encoder and BEV queries of every camera frame that attend into its images, by multi-scale
deformable attention, and into each other.
"""

from __future__ import annotations

import math
from typing import cast

import jaxtyping as jt
import lightning as L
import torch
import torch.nn.functional as F
from timm.models import FeatureListNet
from torch import nn
from typing_extensions import override

from py123d_garage.common.config_help.import_string import import_class
from py123d_garage.common.image_normalization import ImageNormalization
from py123d_garage.common.kernelizable import kernelizable
from py123d_garage.config.schema.policy.bevformer_config import BevEncoderConfig, BevformerConfig
from py123d_garage.policy.base_bev.bev_encoder import AttentionLayout, BaseBevEncoder, BevEncoding
from py123d_garage.policy.base_bev.blocks.downsampler import BevDownsampler
from py123d_garage.policy.base_bev.blocks.self_attention import SelfAttentionBlock
from py123d_garage.policy.base_bev.blocks.top_down import TopDown
from py123d_garage.policy.base_bev.blocks.vision_encoder import build_vision_encoder
from py123d_garage.policy.base_bev.features import project_pillars
from py123d_garage.policy.bevformer.feature_pyramid import SimpleFeaturePyramid


@kernelizable
def multi_scale_deformable_attention(
    value: jt.Float[torch.Tensor, "batch values heads head_channels"],
    spatial_shapes: list[tuple[int, int]],
    sampling_locations: jt.Float[torch.Tensor, "batch queries heads levels points 2"],
    attention_weights: jt.Float[torch.Tensor, "batch queries heads levels points"],
    query_active: jt.Bool[torch.Tensor, "batch queries"] | None = None,
) -> jt.Float[torch.Tensor, "batch queries channels"]:
    """
    Samples every level of value bilinearly at the sampling locations and sums the samples by the attention weights.

    Args:
        value: the flattened feature maps of all levels, split into heads.
        spatial_shapes: height and width of each level, in the order the levels are flattened.
        sampling_locations: normalized (x, y) sampling locations, [0, 1] inside the map.
        attention_weights: weight of each sample, summing to one over the levels and points of a head.
        query_active: per query of each batch entry, whether its output is read; the others come out as zeros with zero
            gradients. None reads every query.

    Returns:
        the weighted samples, heads concatenated.
    """
    batch, _, num_heads, head_channels = value.shape
    _, num_queries, _, num_levels, num_points, _ = sampling_locations.shape
    sampling_grids = 2.0 * sampling_locations - 1.0
    samples_per_level: list[torch.Tensor] = []
    level_start = 0
    for level, (height, width) in enumerate(spatial_shapes):
        level_value = (
            value[:, level_start : level_start + height * width]
            .flatten(2)
            .transpose(1, 2)
            .reshape(batch * num_heads, head_channels, height, width)
        )
        level_start += height * width
        level_grid = sampling_grids[:, :, :, level].transpose(1, 2).flatten(0, 1)
        samples_per_level.append(
            F.grid_sample(level_value, level_grid, mode="bilinear", padding_mode="zeros", align_corners=False),
        )
    sample_weights = attention_weights.transpose(1, 2).reshape(
        batch * num_heads,
        1,
        num_queries,
        num_levels * num_points,
    )
    output = (torch.stack(samples_per_level, dim=-2).flatten(-2) * sample_weights).sum(-1)
    output = output.view(batch, num_heads * head_channels, num_queries).transpose(1, 2)
    if query_active is not None:
        output = output * query_active[..., None].to(output.dtype)
    return output.contiguous()


def sampling_statistics(
    sampling_locations: jt.Float[torch.Tensor, "batch queries heads levels points anchors 2"],
    attention_weights: jt.Float[torch.Tensor, "batch queries heads levels samples"],
    query_active: jt.Bool[torch.Tensor, "batch queries"] | None,
    anchor_visible: jt.Bool[torch.Tensor, "batch queries anchors"] | None,
    sampling_offsets: jt.Float[torch.Tensor, "batch queries heads levels points anchors 2"],
    fixed_offsets: jt.Float[torch.Tensor, "heads levels points anchors 2"],
) -> jt.Float[torch.Tensor, "9 levels"]:
    """
    Sums over one deformable attention call from which each image level's attention share, off-image samples and reach
    follow, and the attention's spread over all samples of a head.

    Only queries the view sees count; unweighted counts leave out the samples of reference points the view does not
    see, whose attention weight is masked to zero.

    Args:
        sampling_locations: normalized sampling locations.
        attention_weights: the softmax weights, samples running (point of the reference point, reference point).
        query_active: the queries the view sees; None for all.
        anchor_visible: whether each reference point lies inside the image; None for all.
        sampling_offsets: each sample's offset from its reference point, in pixels of its level.
        fixed_offsets: the part of the offsets every query shares, the sampling offsets' bias.

    Returns:
        per level: the attention weight it receives, the number of (query, head) pairs, the weight on samples off the
        image, the number of visible samples, the number of visible samples off the image, the attention-weighted
        offset length in the level's pixels, and the length of the query-dependent part of the offsets (the offset
        minus its fixed part) summed over the visible samples. Then per (query, head) the attention entropy over all
        samples and the top sample's weight, each sum split evenly over the levels.
    """
    batch, queries, heads, levels = attention_weights.shape[:4]
    weights = attention_weights.float()
    offsets = sampling_offsets.float()
    offset_length = offsets.pow(2).sum(-1).sqrt().flatten(4, 5)
    content_length = (offsets - fixed_offsets.float()).pow(2).sum(-1).sqrt().flatten(4, 5)
    head_weights = weights.flatten(3)
    entropy = -(head_weights * head_weights.clamp(min=1e-12).log()).sum(-1)
    top_weight = head_weights.max(-1).values
    off_image = ((sampling_locations < 0.0) | (sampling_locations > 1.0)).any(-1).flatten(4, 5).float()
    active = (torch.ones(batch, queries, device=weights.device) if query_active is None else query_active.float())[
        :,
        :,
        None,
        None,
        None,
    ]
    visible = (
        torch.ones_like(weights)
        if anchor_visible is None
        else anchor_visible[:, :, None, None, None, :].expand(*sampling_locations.shape[:-1]).flatten(4, 5).float()
    ) * active
    level_sum = (0, 1, 2, 4)
    head_active = active[..., 0, 0]
    return torch.stack(
        [
            (weights * active).sum(level_sum),
            (active.sum() * heads).expand(levels),
            (weights * off_image * active).sum(level_sum),
            visible.sum(level_sum),
            (off_image * visible).sum(level_sum),
            (weights * offset_length * active).sum(level_sum),
            (content_length * visible).sum(level_sum),
            ((entropy * head_active).sum() / levels).expand(levels),
            ((top_weight * head_active).sum() / levels).expand(levels),
        ],
    )


class MSDeformableAttention3D(nn.Module):
    """Deformable attention whose queries sample the image around several reference points, one per pillar height."""

    def __init__(
        self,
        embed_dims: int,
        num_heads: int,
        num_levels: int,
        num_points: int,
        num_anchors: int,
        points_start_near: bool,
    ) -> None:
        """
        Initializes the offset, weight and value projections.

        Args:
            embed_dims: width of the queries and the values.
            num_heads: attention heads.
            num_levels: feature map levels of the values.
            num_points: samples per head and level, split evenly across the reference points of a query.
            num_anchors: reference points of a query, its pillar heights.
            points_start_near: each reference point's samples start 1, 2, ... cells out, instead of all samples of a
                query 1 to num_points cells out.
        """
        super().__init__()  # pyright: ignore[reportUnknownMemberType]
        self.points_start_near = points_start_near
        self.num_heads = num_heads
        self.num_levels = num_levels
        self.num_points = num_points
        self.num_anchors = num_anchors
        # Set to a list to collect each call's sampling_statistics, as the deformable sampling monitor does; None skips them.
        self.sampling_statistics: list[torch.Tensor] | None = None
        self.sampling_offsets = nn.Linear(embed_dims, num_heads * num_levels * num_points * 2)
        self.attention_weights = nn.Linear(embed_dims, num_heads * num_levels * num_points)
        self.value_proj = nn.Linear(embed_dims, embed_dims)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        """
        Starts each head's samples on a ray of its own direction and the attention weights uniform.

        The samples sit 1 to num_points cells out on their level, interleaved across the reference points; with
        points_start_near each reference point's samples sit 1, 2, ... cells out. A ray of 8 cells puts 53 % of a 9x13
        level's samples off the image, where they return zero and get no location gradient.
        """
        nn.init.zeros_(self.sampling_offsets.weight)
        thetas = torch.arange(self.num_heads, dtype=torch.float32) * (2.0 * math.pi / self.num_heads)
        directions = torch.stack([thetas.cos(), thetas.sin()], -1)
        directions = directions / directions.abs().max(-1, keepdim=True).values
        ray = directions.view(self.num_heads, 1, 1, 2).repeat(1, self.num_levels, self.num_points, 1)
        # Points run (point of the reference point, reference point), as forward views the offsets.
        distance = torch.arange(self.num_points, dtype=torch.float32)
        if self.points_start_near:
            distance = distance // self.num_anchors
        distance = distance + 1
        ray = ray * distance.view(1, 1, -1, 1)
        with torch.no_grad():
            self.sampling_offsets.bias.copy_(ray.view(-1))
        nn.init.zeros_(self.attention_weights.weight)
        nn.init.zeros_(self.attention_weights.bias)
        nn.init.xavier_uniform_(self.value_proj.weight)
        nn.init.zeros_(self.value_proj.bias)

    @override
    def forward(
        self,
        query: jt.Float[torch.Tensor, "batch queries channels"],
        value: jt.Float[torch.Tensor, "batch values channels"],
        reference_points: jt.Float[torch.Tensor, "batch queries anchors 2"],
        spatial_shapes: list[tuple[int, int]],
        query_active: jt.Bool[torch.Tensor, "batch queries"] | None = None,
        anchor_visible: jt.Bool[torch.Tensor, "batch queries anchors"] | None = None,
    ) -> jt.Float[torch.Tensor, "batch queries channels"]:
        """
        Samples value around the reference points of each query.

        Args:
            query: the queries, which predict the sampling offsets and the attention weights.
            value: the flattened feature maps of all levels.
            reference_points: normalized (x, y) image locations of each query's pillar heights.
            spatial_shapes: height and width of each level of value.
            query_active: the queries whose output the caller uses; the fused sampling skips the others and returns
                zeros for them. None uses every query.
            anchor_visible: whether each reference point lies inside the image; the samples of the others get no
                attention weight, so a query's output does not shrink with the share of its pillar the view sees. None
                weights every reference point.

        Returns:
            the attended values; the caller projects them.
        """
        batch, num_queries, _ = query.shape
        num_values = value.shape[1]
        num_anchors = reference_points.shape[2]
        value = self.value_proj(value).view(batch, num_values, self.num_heads, -1)
        sampling_offsets = self.sampling_offsets(query).view(
            batch,
            num_queries,
            self.num_heads,
            self.num_levels,
            self.num_points // num_anchors,
            num_anchors,
            2,
        )
        # Filled on the device: a tensor from a Python list is a host-to-device copy, which a recorded step forbids.
        offset_normalizer = torch.stack(
            [
                torch.stack((sampling_offsets.new_full((), float(width)), sampling_offsets.new_full((), float(height))))
                for height, width in spatial_shapes
            ],
        )
        sampling_locations = (
            reference_points[:, :, None, None, None, :, :]
            + sampling_offsets / offset_normalizer[None, None, None, :, None, None, :]
        )
        attention_logits = self.attention_weights(query).view(
            batch,
            num_queries,
            self.num_heads,
            self.num_levels,
            self.num_points // num_anchors,
            num_anchors,
        )
        if anchor_visible is not None:
            # A query that sees none of its reference points ends uniform; its caller drops the view.
            attention_logits = attention_logits.masked_fill(~anchor_visible[:, :, None, None, None, :], -1e4)
        attention_weights = (
            attention_logits.reshape(batch, num_queries, self.num_heads, self.num_levels * self.num_points)
            .softmax(-1)
            .view(batch, num_queries, self.num_heads, self.num_levels, self.num_points)
        )
        if self.sampling_statistics is not None:
            self.sampling_statistics.append(
                sampling_statistics(
                    sampling_locations.detach(),
                    attention_weights.detach(),
                    query_active,
                    anchor_visible,
                    sampling_offsets.detach(),
                    self.sampling_offsets.bias.detach().view(sampling_offsets.shape[2:]),
                ),
            )
        return multi_scale_deformable_attention(
            value,
            spatial_shapes,
            sampling_locations.flatten(4, 5),
            attention_weights,
            query_active,
        )


class SpatialCrossAttention(nn.Module):
    """Each BEV query samples the camera views that see its pillar; the samples of these views are averaged."""

    def __init__(
        self,
        embed_dims: int,
        num_heads: int,
        num_levels: int,
        num_points: int,
        num_anchors: int,
        points_start_near: bool,
        mask_unseen_pillar_heights: bool,
        dropout: float,
    ) -> None:
        """
        Initializes the deformable attention and the output projection.

        Args:
            embed_dims: width of the queries and the image features.
            num_heads: attention heads.
            num_levels: image feature levels.
            num_points: samples per head and level, split evenly across the pillar heights.
            num_anchors: pillar heights of a query.
            points_start_near: each pillar height's samples start 1, 2, ... cells out.
            mask_unseen_pillar_heights: inside a view that sees a query, the pillar heights behind it or off its image
                get no attention weight; without it they keep their share while their samples read zeros.
            dropout: dropout on the output.
        """
        super().__init__()  # pyright: ignore[reportUnknownMemberType]
        self.mask_unseen_pillar_heights = mask_unseen_pillar_heights
        self.deformable_attention = MSDeformableAttention3D(
            embed_dims,
            num_heads,
            num_levels,
            num_points,
            num_anchors,
            points_start_near,
        )
        self.output_proj = nn.Linear(embed_dims, embed_dims)
        self.dropout = nn.Dropout(dropout)
        nn.init.xavier_uniform_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

    @override
    def forward(
        self,
        query: jt.Float[torch.Tensor, "batch queries channels"],
        query_embedding: jt.Float[torch.Tensor, "batch queries channels"],
        image_features: jt.Float[torch.Tensor, "batch views values channels"],
        reference_points_image: jt.Float[torch.Tensor, "batch views queries anchors 2"],
        reference_points_visible: jt.Bool[torch.Tensor, "batch views queries anchors"],
        spatial_shapes: list[tuple[int, int]],
        add_residual: bool = True,
    ) -> jt.Float[torch.Tensor, "batch queries channels"]:
        """
        Attends from the BEV queries into the image features of every view.

        Args:
            query: the BEV queries.
            query_embedding: the cell and frame of each query, added to the query that picks the sampling offsets and
                weights, not to the residual.
            image_features: the flattened feature maps of all levels, per view.
            reference_points_image: normalized (x, y) image locations of each query's pillar heights, per view.
            reference_points_visible: whether each pillar height lies in front of the view and inside its image.
            spatial_shapes: height and width of each image feature level.
            add_residual: add the query to the output; a pre-norm layer passes its normalized query and adds the
                residual itself.

        Returns:
            the updated BEV queries, or only the attention's update without add_residual.
        """
        batch, num_views, num_values, embed_dims = image_features.shape
        num_queries = query.shape[1]
        # Every query samples every view and the views that miss its pillar are masked out, so the shapes stay fixed.
        positioned_query = query + query_embedding
        view_sees_query = reference_points_visible.any(-1)
        view_samples = self.deformable_attention(
            positioned_query[:, None].expand(-1, num_views, -1, -1).reshape(batch * num_views, num_queries, embed_dims),
            image_features.reshape(batch * num_views, num_values, embed_dims),
            reference_points_image.flatten(0, 1),
            spatial_shapes,
            # The mean below drops the views that miss a query, so their samples need not be drawn.
            view_sees_query.flatten(0, 1),
            reference_points_visible.flatten(0, 1) if self.mask_unseen_pillar_heights else None,
        ).view(batch, num_views, num_queries, embed_dims)
        num_seeing_views = view_sees_query.sum(1).clamp(min=1)
        mean_samples = (view_samples * view_sees_query[..., None]).sum(1) / num_seeing_views[..., None]
        update = self.dropout(self.output_proj(mean_samples))
        return update + query if add_residual else update


class FusionLayer(nn.Module):
    """
    Cross-attention into each frame's images, then self-attention over all frames' BEV queries and an FFN, pre-norm.

    Each block reads its LayerNorm of the residual stream and adds its output to the stream; the registers join the
    self-attention and skip the cross-attention.
    """

    def __init__(
        self,
        bev_encoder_config: BevEncoderConfig,
        num_levels: int,
    ) -> None:
        """
        Initializes the cross-attention, its LayerNorm and the self-attention block.

        Args:
            bev_encoder_config: the BEV encoder section of the BEVFormer config.
            num_levels: image feature levels the spatial cross-attention samples.
        """
        super().__init__()  # pyright: ignore[reportUnknownMemberType]
        embed_dims = bev_encoder_config.embed_dims
        self.spatial_cross_attention = SpatialCrossAttention(
            embed_dims,
            bev_encoder_config.deformable_attention_num_heads,
            num_levels,
            bev_encoder_config.num_spatial_points,
            len(bev_encoder_config.pillar_heights_m),
            bev_encoder_config.spatial_points_start_near,
            bev_encoder_config.mask_unseen_pillar_heights,
            bev_encoder_config.attention_dropout,
        )
        self.spatial_norm = nn.LayerNorm(embed_dims)
        self.self_attention_block = SelfAttentionBlock(
            embed_dims,
            bev_encoder_config.self_attention_num_heads,
            bev_encoder_config.feedforward_channels,
            bev_encoder_config.attention_dropout,
            bev_encoder_config.feedforward_dropout,
            bev_encoder_config.attention_weight_dropout,
            bev_encoder_config.pre_norm_fusion_layers,
            bev_encoder_config.qk_norm_fusion_layers,
            bev_encoder_config.fusion_feedforward_activation,
        )
        self.pre_norm = bev_encoder_config.pre_norm_fusion_layers

    @override
    def forward(
        self,
        query: jt.Float[torch.Tensor, "batch frames queries channels"],
        query_embedding: jt.Float[torch.Tensor, "frames queries channels"],
        image_features: jt.Float[torch.Tensor, "batch frames views values channels"],
        reference_points: jt.Float[torch.Tensor, "batch frames views queries anchors 2"],
        reference_points_visible: jt.Bool[torch.Tensor, "batch frames views queries anchors"],
        spatial_shapes: list[tuple[int, int]],
        registers: jt.Float[torch.Tensor, "batch registers channels"] | None = None,
    ) -> tuple[
        jt.Float[torch.Tensor, "batch frames queries channels"],
        jt.Float[torch.Tensor, "batch registers channels"] | None,
    ]:
        """
        Updates the residual streams of the BEV queries of every frame and of the registers once.

        Args:
            query: the BEV queries, one grid per camera frame.
            query_embedding: the cell and frame of each query, added to the queries of the spatial cross-attention and to
                the self-attention's queries and keys.
            image_features: the flattened image feature levels, per frame and view.
            reference_points: normalized image locations of each query's pillar heights, per frame and view.
            reference_points_visible: whether each pillar height lies in front of the view and inside its image.
            spatial_shapes: height and width of each image feature level.
            registers: tokens that join the self-attention and skip the spatial cross-attention; None for none.

        Returns:
            the updated residual streams of the BEV queries and the registers.
        """
        batch, num_frames, num_queries, embed_dims = query.shape
        num_bev_tokens = num_frames * num_queries
        if not self.pre_norm:
            # Post-norm: the cross-attention adds its update to the queries, a LayerNorm follows.
            stream = self.spatial_norm(
                self.spatial_cross_attention(
                    query.flatten(0, 1),
                    query_embedding.expand(batch, -1, -1, -1).flatten(0, 1),
                    image_features.flatten(0, 1),
                    reference_points.flatten(0, 1),
                    reference_points_visible.flatten(0, 1),
                    spatial_shapes,
                ),
            ).view(batch, num_bev_tokens, embed_dims)
            return self._self_attention(stream, query_embedding, registers, (batch, num_frames, num_queries))
        stream = query.reshape(batch, num_bev_tokens, embed_dims) + self.spatial_cross_attention(
            self.spatial_norm(query).flatten(0, 1),
            query_embedding.expand(batch, -1, -1, -1).flatten(0, 1),
            image_features.flatten(0, 1),
            reference_points.flatten(0, 1),
            reference_points_visible.flatten(0, 1),
            spatial_shapes,
            add_residual=False,
        ).view(batch, num_bev_tokens, embed_dims)
        return self._self_attention(stream, query_embedding, registers, (batch, num_frames, num_queries))

    def _self_attention(
        self,
        stream: jt.Float[torch.Tensor, "batch tokens channels"],
        query_embedding: jt.Float[torch.Tensor, "frames queries channels"],
        registers: jt.Float[torch.Tensor, "batch registers channels"] | None,
        shape: tuple[int, int, int],
    ) -> tuple[
        jt.Float[torch.Tensor, "batch frames queries channels"],
        jt.Float[torch.Tensor, "batch registers channels"] | None,
    ]:
        """
        Runs the self-attention block over all frames' BEV queries and the registers.

        Args:
            stream: the BEV queries of every frame after the cross-attention, flattened.
            query_embedding: the cell and frame of each query.
            registers: tokens that join the self-attention; None for none.
            shape: batch, frames and queries per frame.

        Returns:
            the updated BEV queries per frame and the registers.
        """
        batch, num_frames, num_queries = shape
        num_bev_tokens, embed_dims = num_frames * num_queries, stream.shape[-1]
        embedding = query_embedding.flatten(0, 1).expand(batch, -1, -1)
        if registers is not None:
            registers = registers.to(stream.dtype)
            stream = torch.cat([stream, registers], dim=1)
            embedding = torch.cat([embedding, torch.zeros_like(registers)], dim=1)
        stream = self.self_attention_block(stream, embedding)
        registers = stream[:, num_bev_tokens:] if registers is not None else None
        return stream[:, :num_bev_tokens].reshape(batch, num_frames, num_queries, embed_dims), registers


class BevEncoder(BaseBevEncoder):
    """A timm image encoder and fusion layers building every frame's BEV, the current one down to the planning grid."""

    def __init__(self, config: BevformerConfig, vision_encoder_pretrained: bool) -> None:
        """
        Initializes the image encoder, the BEV queries, the fusion layers, the down-sampling stages and the top-down
        path to the BEV heads.

        Args:
            config: global config dataclass of BEVFormer.
            vision_encoder_pretrained: whether timm fetches pretrained image encoder weights.

        Raises:
            ValueError: if the BEV query grid does not halve down to the planning grid.
        """
        super().__init__()  # pyright: ignore[reportUnknownMemberType]
        self._config = config
        bev_encoder_config = config.bev_encoder_config
        lidar_config = config.lidar_config
        camera_config = config.camera_config
        embed_dims = bev_encoder_config.embed_dims
        self.vision_encoder = cast(
            FeatureListNet,
            build_vision_encoder(
                bev_encoder_config.vision_encoder_architecture,
                vision_encoder_pretrained,
                bev_encoder_config.vision_encoder_feature_indices,
                bev_encoder_config.vision_encoder_kwargs,
                bev_encoder_config.vision_encoder_final_norm,
            ),
        )
        self.image_normalization = ImageNormalization(self.vision_encoder)
        image_channels = cast(list[int], self.vision_encoder.feature_info.channels())  # pyright: ignore[reportUnknownMemberType]
        image_reductions = cast(list[int], self.vision_encoder.feature_info.reduction())  # pyright: ignore[reportUnknownMemberType]
        self.image_pyramid: SimpleFeaturePyramid | None = None
        # Merges several tapped blocks into the one map the pyramid is built from; one block needs no merge.
        self.image_merge: nn.Conv2d | None = None
        level_channels = image_channels
        if bev_encoder_config.image_simple_feature_pyramid:
            if len(set(image_channels)) != 1 or len(set(image_reductions)) != 1:
                raise ValueError(
                    "the simple feature pyramid needs image feature levels of one width and resolution, got "
                    f"channels {image_channels} at strides {image_reductions}",
                )
            if len(image_channels) > 1:
                self.image_merge = nn.Conv2d(sum(image_channels), image_channels[0], 1)
            self.image_pyramid = SimpleFeaturePyramid(image_channels[0], bev_encoder_config.image_pyramid_ceil_pool)
            level_channels = self.image_pyramid.channels
        self.image_projections = nn.ModuleList(
            [
                # GroupNorm after the projection, as in Deformable DETR, so the attentions get tokens of one scale from
                # any image encoder.
                nn.Sequential(nn.Conv2d(channels, embed_dims, 1), nn.GroupNorm(32, embed_dims))
                if bev_encoder_config.image_projection_norm
                else nn.Conv2d(channels, embed_dims, 1)
                for channels in level_channels
            ],
        )
        if bev_encoder_config.image_projection_smoothing:
            self.image_projections = nn.ModuleList(
                [
                    nn.Sequential(
                        projection,
                        nn.Conv2d(embed_dims, embed_dims, 3, padding=1),
                        nn.GroupNorm(32, embed_dims),
                    )
                    for projection in self.image_projections
                ],
            )
        self.level_embeds = nn.Parameter(
            torch.randn(len(level_channels), embed_dims) * bev_encoder_config.level_embedding_init_std,
        )

        cell_size_m = bev_encoder_config.bev_cell_size_m
        # Rows index y and columns index x, as in the BEV labels.
        self.bev_shape = (
            round((lidar_config.bev_max_y_m - lidar_config.bev_min_y_m) / cell_size_m),
            round((lidar_config.bev_max_x_m - lidar_config.bev_min_x_m) / cell_size_m),
        )
        bev_height, bev_width = self.bev_shape
        num_downsampling_stages = round(math.log2(bev_height / lidar_config.lidar_bev_grid_rows))
        if (bev_height, bev_width) != (
            lidar_config.lidar_bev_grid_rows << num_downsampling_stages,
            lidar_config.lidar_bev_grid_cols << num_downsampling_stages,
        ):
            raise ValueError(
                f"the {bev_height}x{bev_width} BEV query grid must halve down to the "
                f"{lidar_config.lidar_bev_grid_rows}x{lidar_config.lidar_bev_grid_cols} planning grid",
            )
        cell_y_m, cell_x_m = torch.meshgrid(
            lidar_config.bev_min_y_m + (torch.arange(bev_height, dtype=torch.float32) + 0.5) * cell_size_m,
            lidar_config.bev_min_x_m + (torch.arange(bev_width, dtype=torch.float32) + 0.5) * cell_size_m,
            indexing="ij",
        )
        heights_m = torch.tensor(bev_encoder_config.pillar_heights_m, dtype=torch.float32)
        self.register_buffer(
            "pillar_points_m",
            torch.stack(
                [
                    cell_x_m.reshape(-1, 1).expand(-1, len(heights_m)),
                    cell_y_m.reshape(-1, 1).expand(-1, len(heights_m)),
                    heights_m.expand(bev_height * bev_width, -1),
                ],
                -1,
            ).flatten(0, 1),
            persistent=False,
        )
        self.num_pillar_heights = len(heights_m)

        num_frames = 1 + camera_config.num_past_camera_rows if camera_config.past_camera_offset_us else 1
        self.num_frames = num_frames
        self.row_height = camera_config.image_height // num_frames
        self.bev_queries = nn.Parameter(
            torch.randn(bev_height * bev_width, embed_dims) * bev_encoder_config.bev_query_init_std,
        )
        embedding_init_std = bev_encoder_config.embedding_init_std
        self.bev_position_embedding = nn.Parameter(
            torch.randn(bev_height * bev_width, embed_dims) * embedding_init_std,
        )
        self.frame_embedding = nn.Parameter(torch.randn(num_frames, 1, embed_dims) * embedding_init_std)
        # The registers the planning decoder reads, then the attention sinks: tokens the self-attention can park
        # attention on, which nothing reads.
        self.num_fusion_registers: int = bev_encoder_config.num_fusion_registers
        num_registers = self.num_fusion_registers + bev_encoder_config.num_attention_sink_registers
        self.registers = (
            nn.Parameter(torch.randn(1, num_registers, embed_dims) * bev_encoder_config.bev_query_init_std)
            if num_registers
            else None
        )
        self.fusion_layers = nn.ModuleList(
            [FusionLayer(bev_encoder_config, len(level_channels)) for _ in range(bev_encoder_config.num_layers)],
        )
        # Pre-norm layers leave an un-normalized residual stream; the planning grid and the registers read its norm.
        # Post-norm layers end in their own norm.
        self.fusion_output_norm: nn.Module = (
            nn.LayerNorm(embed_dims) if bev_encoder_config.pre_norm_fusion_layers else nn.Identity()
        )
        act_layer = import_class(bev_encoder_config.activation, nn.Module)
        self.downsampling = BevDownsampler(
            embed_dims,
            bev_encoder_config.bev_channels,
            num_downsampling_stages,
            norm_layer=import_class(bev_encoder_config.downsampler_norm, nn.Module),
            act_layer=act_layer,
        )

        self.num_image_features: int = image_channels[-1]
        self.num_lidar_features: int = bev_encoder_config.bev_channels
        self.num_register_features: int = embed_dims if self.num_fusion_registers else 0
        self.image_feature_stride: int = image_reductions[-1]
        # Takes the planning-grid BEV up to the BEV heads' resolution; only with a BEV head.
        self.top_down: TopDown | None = (
            TopDown(config, self.num_lidar_features, act_layer)
            if config.box_detection_config.detect_boxes or config.bev_semantic_config.use_bev_semantic
            else None
        )

    @override
    def training_callbacks(self) -> list[L.Callback]:
        """
        The deformable sampling's health per fusion layer and image level and the learned embeddings' statistics,
        once per epoch.

        Returns:
            the callbacks.
        """
        # Imported here: the callback module reads this module's classes.
        from py123d_garage.policy.bevformer.training_callbacks import (
            DeformableSamplingCallback,
            EmbeddingStatisticsCallback,
            FusionUpdateCallback,
        )

        return [DeformableSamplingCallback(), FusionUpdateCallback(), EmbeddingStatisticsCallback()]

    @override
    def image_token_projections(self) -> list[nn.Module]:
        """
        The projection of each sampled image feature level to the token width.

        Returns:
            one projection per level.
        """
        return list(self.image_projections)

    @override
    def self_attention_layout(self) -> AttentionLayout:
        """
        The fusion layers' self-attention stream.

        Returns:
            every frame's BEV grid, then the registers and the attention sinks.
        """
        num_tokens = 0 if self.registers is None else self.registers.shape[1]
        return AttentionLayout(self.bev_shape, self.num_fusion_registers, num_tokens - self.num_fusion_registers)

    @override
    def forward(
        self,
        image: jt.Float[torch.Tensor, "batch 3 height width"],
        camera_from_bev: jt.Float[torch.Tensor, "batch frames views 4 4"],
        camera_model: jt.Float[torch.Tensor, "batch frames views parameters"],
    ) -> BevEncoding:
        """
        Encodes every tile of the stitched camera image and fuses the BEV queries of all frames with their images.

        Args:
            image: stitched RGB image, values in [0, 255]; one row per frame, oldest on top, one tile per view.
            camera_from_bev: each tile's camera at capture from the BEV frame.
            camera_model: each tile's lens, columns by CameraModelIndex.

        Returns:
            every frame's BEV on the planning grid (the current frame's alone unless a BEV head supervises the past),
            every frame's last image feature level with the views side by side, the registers after the last fusion
            layer, None without registers, and the last image feature level of every frame and view.
        """
        _, num_frames, num_views = camera_from_bev.shape[:3]
        image_features, spatial_shapes, last_image_level = self.encode_rows(
            image,
            num_frames,
            num_views,
        )
        bev_frames, registers = self.fuse(
            image_features,
            spatial_shapes,
            camera_from_bev,
            camera_model,
            every_frame=self._config.supervises_past_bev,
        )
        return BevEncoding(
            bev_frames=bev_frames,
            image_frames=[
                last_image_level[:, frame].permute(0, 2, 3, 1, 4).flatten(3, 4) for frame in range(num_frames)
            ],
            registers=registers,
            frame_image_features=last_image_level,
        )

    def encode_rows(
        self,
        image: jt.Float[torch.Tensor, "batch 3 height width"],
        num_rows: int,
        num_views: int,
    ) -> tuple[
        jt.Float[torch.Tensor, "batch rows views tokens embed"],
        list[tuple[int, int]],
        jt.Float[torch.Tensor, "batch rows views image_channels feat_height feat_width"],
    ]:
        """
        Encodes every tile of a stitched camera image; a tile's features depend on that tile alone.

        Args:
            image: stitched RGB image, values in [0, 255]; one row per frame, oldest on top, one tile per view.
            num_rows: frames stacked in the image.
            num_views: tiles side by side in every row.

        Returns:
            the image tokens of every level with their level embedding, per row and view, the levels' spatial shapes
            and, per row and view, the image map the perspective heads read: the encoder's last level, or with several
            tapped blocks under the pyramid their merged map.
        """
        embed_dims = self._config.bev_encoder_config.embed_dims
        batch, channels, height, width = image.shape
        tiles = (
            self.image_normalization(image)
            .view(batch, channels, num_rows, height // num_rows, num_views, width // num_views)
            .permute(0, 2, 4, 1, 3, 5)
            .flatten(0, 2)
        )
        input_size = self._config.bev_encoder_config.vision_encoder_input_size
        if input_size is not None:
            tiles = cast(
                torch.Tensor,
                F.interpolate(tiles, size=(input_size[0], input_size[1]), mode="bilinear", align_corners=False),  # pyright: ignore[reportUnknownMemberType]
            )
        image_levels = cast(list[torch.Tensor], self.vision_encoder(tiles))
        # The sampled levels; the pyramid's, or the encoder's own. The perspective head reads the encoder's last level.
        sampled_levels = image_levels
        # The map the perspective heads and the image DETR decoder read: the encoder's last level, or the merged one.
        image_map = image_levels[-1]
        if self.image_pyramid is not None:
            if self.image_merge is not None:
                image_map = self.image_merge(torch.cat(image_levels, dim=1))
            sampled_levels = self.image_pyramid(image_map)
        spatial_shapes = [(level.shape[2], level.shape[3]) for level in sampled_levels]
        image_tokens = [
            projection(level).flatten(2).transpose(1, 2)
            for projection, level in zip(self.image_projections, sampled_levels, strict=True)
        ]
        # The level embedding in the tokens' dtype: an fp32 add would promote the bf16 tokens to fp32, which every
        # layer's value projection then casts back.
        image_features = torch.cat(
            [tokens + self.level_embeds[index].to(tokens.dtype) for index, tokens in enumerate(image_tokens)],
            dim=1,
        ).view(batch, num_rows, num_views, -1, embed_dims)
        return (
            image_features,
            spatial_shapes,
            image_map.view(batch, num_rows, num_views, *image_map.shape[1:]),
        )

    def stream(
        self,
        image: jt.Float[torch.Tensor, "batch 3 row_height width"],
        past_frame_features: list[jt.Float[torch.Tensor, "batch views tokens embed"]],
        camera_from_bev: jt.Float[torch.Tensor, "batch frames views 4 4"],
        camera_model: jt.Float[torch.Tensor, "batch frames views parameters"],
    ) -> tuple[BevEncoding, jt.Float[torch.Tensor, "batch views tokens embed"]]:
        """
        Encodes the current frame and fuses it with the image features the past frames returned.

        Args:
            image: the current frame's row, values in [0, 255], one tile per view.
            past_frame_features: the past frames' image features nearest first, one past_camera_offset_us apart,
                possibly fewer than the past rows; the canvas repeats the oldest frame a rollout has.
            camera_from_bev: every row's cameras at capture from the BEV frame, the rows as the canvas stacks them.
            camera_model: every row's lenses, columns by CameraModelIndex.

        Returns:
            the current frame's BEV on the planning grid, its last image feature level with the views side by side and
            the registers after the last fusion layer or None, and its image features for the later frames.
        """
        _, num_frames, num_views = camera_from_bev.shape[:3]
        assert num_frames == self.num_frames, (
            f"the camera geometry covers {num_frames} rows, the canvas {self.num_frames}"
        )
        image_features, spatial_shapes, last_image_level = self.encode_rows(
            image,
            1,
            num_views,
        )
        frame_features = image_features[:, 0]
        frames = [frame_features, *past_frame_features]
        frames += [frames[-1]] * (num_frames - len(frames))
        bev_frames, registers = self.fuse(
            torch.stack(frames[::-1], dim=1),
            spatial_shapes,
            camera_from_bev,
            camera_model,
        )
        encoding = BevEncoding(
            bev_frames=bev_frames,
            image_frames=[last_image_level[:, 0].permute(0, 2, 3, 1, 4).flatten(3, 4)],
            registers=registers,
        )
        return encoding, frame_features

    def fuse(
        self,
        image_features: jt.Float[torch.Tensor, "batch frames views tokens embed"],
        spatial_shapes: list[tuple[int, int]],
        camera_from_bev: jt.Float[torch.Tensor, "batch frames views 4 4"],
        camera_model: jt.Float[torch.Tensor, "batch frames views parameters"],
        every_frame: bool = False,
    ) -> tuple[
        list[jt.Float[torch.Tensor, "batch bev_channels grid_rows grid_cols"]],
        jt.Float[torch.Tensor, "batch registers channels"] | None,
    ]:
        """
        Fuses the BEV queries of all frames with their image features.

        Args:
            image_features: every frame's image tokens with their level embedding, the frames oldest first.
            spatial_shapes: the image levels' spatial shapes.
            camera_from_bev: each tile's camera at capture from the BEV frame.
            camera_model: each tile's lens, columns by CameraModelIndex.
            every_frame: take every frame's BEV down to the planning grid, not the current frame's alone.

        Returns:
            every frame's BEV on the planning grid with every_frame, else the current frame's alone, and the registers after the last fusion layer, None without
            registers.
        """
        batch, num_frames, num_views = camera_from_bev.shape[:3]
        embed_dims = self._config.bev_encoder_config.embed_dims
        bev_height, bev_width = self.bev_shape
        num_queries = bev_height * bev_width
        reference_points, reference_points_visible = project_pillars(
            cast(torch.Tensor, self.pillar_points_m),
            camera_from_bev,
            camera_model,
        )
        reference_points = reference_points.view(batch, num_frames, num_views, num_queries, self.num_pillar_heights, 2)
        reference_points_visible = reference_points_visible.view(
            batch,
            num_frames,
            num_views,
            num_queries,
            self.num_pillar_heights,
        )
        query_embedding = self.bev_position_embedding + self.frame_embedding[-num_frames:]
        query = self.bev_queries.expand(batch, num_frames, -1, -1)
        registers = self.registers.expand(batch, -1, -1) if self.registers is not None else None
        for fusion_layer in self.fusion_layers:
            query, registers = fusion_layer(
                query,
                query_embedding,
                image_features,
                reference_points,
                reference_points_visible,
                spatial_shapes,
                registers,
            )
        query = self.fusion_output_norm(query)
        # The attention sinks end here.
        registers = (
            self.fusion_output_norm(registers[:, : self.num_fusion_registers])
            if registers is not None and self.num_fusion_registers
            else None
        )
        grids = query if every_frame else query[:, -1:]
        grids = grids.transpose(2, 3).reshape(-1, embed_dims, bev_height, bev_width)
        return list(self.downsampling(grids).unflatten(0, (batch, -1)).unbind(1)), registers
