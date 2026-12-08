# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI
# Adapted from kesai-labs/lead (MIT License).

"""
TransFuser backbones: the image and LiDAR branches fused by transformers, and the streaming variant whose image
branch takes no fusion add-back, so a frame's image tokens can be cached and reused.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Iterator
from typing import Any, TypeAlias, cast

import jaxtyping as jt
import timm
import torch
import torch.nn.functional as F
from timm.models import FeatureListNet
from torch import nn
from typing_extensions import override

from py123d_garage.common.image_normalization import ImageNormalization
from py123d_garage.common.kernelizable import kernelizable
from py123d_garage.config.schema.policy.transfuser_config import TransfuserConfig
from py123d_garage.policy.base_bev.bev_encoder import BaseBevEncoder, BevEncoding
from py123d_garage.policy.base_bev.blocks.camera_embedding import CanvasRayEmbedding
from py123d_garage.policy.base_bev.blocks.self_attention import SelfAttentionBlock
from py123d_garage.policy.base_bev.blocks.top_down import TopDown
from py123d_garage.policy.base_bev.blocks.upsample import bilinear_upsample


def _stages(encoder: FeatureListNet) -> list[list[nn.Module]]:
    """
    Splits a timm encoder's blocks into its four feature stages, a stem that returns features folded into the first.

    Args:
        encoder: the encoder.

    Returns:
        the blocks of each stage, in order.
    """
    stages: list[list[nn.Module]] = [[]]
    return_layers = _return_layers(encoder)
    for name, module in encoder.items():
        stages[-1].append(module)
        if name in return_layers:
            stages.append([])
    stages = [stage for stage in stages if stage]
    if len(stages) > 4:
        stages = [stages[0] + stages[1], *stages[2:]]
    assert len(stages) == 4, f"expected four feature stages, got {len(stages)}"
    return stages


def _run_blocks(blocks: list[nn.Module], features: torch.Tensor) -> torch.Tensor:
    """
    Runs blocks in order.

    Args:
        blocks: the blocks.
        features: their input.

    Returns:
        the last block's output.
    """
    for block in blocks:
        features = block(features)
    return features


@kernelizable
def upsample_add(
    features: jt.Float[torch.Tensor, "batch channels height width"],
    grid: jt.Float[torch.Tensor, "batch channels grid_height grid_width"],
) -> jt.Float[torch.Tensor, "batch channels height width"]:
    """
    Adds a fusion transformer's grid to a feature map, resampled bilinearly to the map's size.

    Args:
        features: the feature map.
        grid: the fusion transformer's grid for it, at the map's size or smaller.

    Returns:
        the feature map plus the resampled grid.
    """
    return features + bilinear_upsample(grid, (features.shape[2], features.shape[3]))


@kernelizable
def stage_on_identical_samples(
    stage: Callable[[torch.Tensor], torch.Tensor],
    single: jt.Float[torch.Tensor, "1 channels height width"],
    batch: int,
) -> torch.Tensor:
    """
    Runs a stage of a branch on a batch of copies of one sample, e.g. the latent BEV grid every sample shares.

    A kernel may run the stage once and expand its output: the same outputs and gradients, only BatchNorm's running
    variance then counts one sample.

    Args:
        stage: the blocks to run.
        single: the one sample.
        batch: the batch size.

    Returns:
        the stage's output for every copy.
    """
    return stage(single.expand(batch, *single.shape[1:]).contiguous())


class EvenAdaptiveAvgPool2d(nn.AdaptiveAvgPool2d):
    """AdaptiveAvgPool2d that runs avg_pool2d when the output size divides the input, whose backward inductor can fuse."""

    @override
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Pools the input to output_size."""
        height, width = input.shape[-2:]
        size = self.output_size if isinstance(self.output_size, tuple) else (self.output_size, self.output_size)
        out_height = height if size[0] is None else size[0]
        out_width = width if size[1] is None else size[1]
        if height % out_height or width % out_width:
            return super().forward(input)
        window = (height // out_height, width // out_width)
        return F.avg_pool2d(input, kernel_size=window, stride=window)


def _feature_info_int(encoder: FeatureListNet, index: int, key: str) -> int:
    """
    Reads an integer property of one feature level of a timm encoder.

    Args:
        encoder: the timm feature encoder.
        index: index of the feature level.
        key: name of the property, e.g. "num_chs".

    Returns:
        the property's value.
    """
    return cast(int, encoder.feature_info.info[index][key])  # pyright: ignore[reportUnknownMemberType]


def _return_layers(encoder: FeatureListNet) -> dict[str, str]:
    """
    Reads the names of a timm encoder's feature-returning layers.

    Args:
        encoder: the timm feature encoder.

    Returns:
        the returned layer names, mapped to their output names.
    """
    return cast("dict[str, str]", encoder.return_layers)  # pyright: ignore[reportUnknownMemberType]


class BevEncoder(BaseBevEncoder):
    """TransFuser BEV encoder that fuses image and LiDAR features with transformers at four resolutions."""

    # Whether the encoder encodes every canvas row on its own, which bev_per_frame needs.
    encodes_rows = False

    def __init__(self, config: TransfuserConfig, vision_encoder_pretrained: bool):
        """
        Initializes the TransFuser BEV encoder with dual encoder branches and fusion modules.

        Args:
            config: global config dataclass of TransFuser.
            vision_encoder_pretrained: whether timm fetches pretrained image encoder weights.
        """
        super().__init__()  # pyright: ignore[reportUnknownMemberType]
        self._config = config
        if config.bev_encoder_config.bev_per_frame and not self.encodes_rows:
            raise ValueError(
                "bev_per_frame needs StreamingBevEncoder, which encodes every canvas row on its own; "
                f"{type(self).__name__} fuses the canvas as one image.",
            )
        if config.supervises_past_bev and not config.bev_encoder_config.bev_per_frame:
            raise ValueError(
                "supervise_past_frames on a BEV head needs bev_per_frame: one BEV of all frames has no past frame's "
                "BEV to score against the past labels.",
            )

        self.vision_encoder = cast(
            FeatureListNet,
            timm.create_model(
                config.bev_encoder_config.vision_encoder_architecture,
                pretrained=vision_encoder_pretrained,
                features_only=True,
            ),
        )
        self.image_normalization = ImageNormalization(self.vision_encoder)
        self.avgpool_img = EvenAdaptiveAvgPool2d(
            (
                config.camera_config.img_vert_anchors,
                config.camera_config.img_horz_anchors,
            ),
        )
        image_start_index = 0
        if len(_return_layers(self.vision_encoder)) > 4:
            image_start_index += 1
        self.num_image_features: int = _feature_info_int(
            self.vision_encoder,
            image_start_index + 3,
            "num_chs",
        )

        image_channels = [_feature_info_int(self.vision_encoder, image_start_index + i, "num_chs") for i in range(4)]
        bev_grid = (config.lidar_config.lidar_bev_grid_rows, config.lidar_config.lidar_bev_grid_cols)
        # In latent mode a fixed 2-channel positional grid replaces the LiDAR raster.
        self.lidar_encoder = cast(
            FeatureListNet,
            timm.create_model(
                config.bev_encoder_config.lidar_encoder_architecture,
                pretrained=False,
                in_chans=2 if config.bev_encoder_config.latent else config.lidar_config.lidar_in_channels,
                features_only=True,
            ),
        )
        lidar_start_index = 0
        if len(_return_layers(self.lidar_encoder)) > 4:
            lidar_start_index += 1
        lidar_channels = [_feature_info_int(self.lidar_encoder, lidar_start_index + i, "num_chs") for i in range(4)]
        self.lidar_channel_to_img = nn.ModuleList(
            [nn.Conv2d(lidar_channels[i], image_channels[i], kernel_size=1) for i in range(4)],
        )
        self.img_channel_to_lidar = nn.ModuleList(
            [nn.Conv2d(image_channels[i], lidar_channels[i], kernel_size=1) for i in range(4)],
        )
        self.avgpool_lidar = EvenAdaptiveAvgPool2d(bev_grid)
        self.num_lidar_features: int = lidar_channels[3]
        self.num_register_features: int = self.num_image_features

        bev_encoder_config = config.bev_encoder_config
        n_head_per_stage = bev_encoder_config.n_head_per_stage or [bev_encoder_config.n_head] * 4
        n_layer_per_stage = bev_encoder_config.n_layer_per_stage or [bev_encoder_config.n_layer] * 4
        self.transformers = nn.ModuleList(
            [
                GPT(
                    n_embd=_feature_info_int(
                        self.vision_encoder,
                        image_start_index + i,
                        "num_chs",
                    ),
                    n_head=n_head_per_stage[i],
                    n_layer=n_layer_per_stage[i],
                    config=config,
                    num_registers=bev_encoder_config.num_fusion_registers if i == 3 else 0,
                    num_attention_sinks=bev_encoder_config.num_attention_sink_registers if i == 3 else 0,
                )
                for i in range(4)
            ],
        )
        # The ray of every image token that enters a fusion transformer, one embedding per stage.
        self.ray_embeddings: nn.ModuleList | None = (
            nn.ModuleList(
                [
                    CanvasRayEmbedding(_feature_info_int(self.vision_encoder, image_start_index + i, "num_chs"))
                    for i in range(4)
                ],
            )
            if bev_encoder_config.camera_ray_embedding
            else None
        )
        self.image_feature_stride: int = _feature_info_int(
            self.vision_encoder,
            image_start_index + 3,
            "reduction",
        )

        # Takes the planning-grid BEV up to the BEV heads' resolution; only with a BEV head.
        self.top_down: TopDown | None = (
            TopDown(config, self.num_lidar_features)
            if config.box_detection_config.detect_boxes or config.bev_semantic_config.use_bev_semantic
            else None
        )

    def _latent_lidar_grid(
        self,
        image: jt.Float[torch.Tensor, "batch ..."],
    ) -> jt.Float[torch.Tensor, "batch 2 lidar_height lidar_width"]:
        """
        Builds the positional-encoding grid that stands in for the LiDAR raster in latent mode.

        Args:
            image: the camera batch, or any tensor of the batch, used for batch size, device and dtype.

        Returns:
            the grid of row and column coordinates in [0, 1] at the LiDAR raster size.
        """
        config = self._config
        x = torch.linspace(
            0,
            1,
            config.lidar_config.bev_width_pixel,
            device=image.device,
        )
        y = torch.linspace(
            0,
            1,
            config.lidar_config.bev_height_pixel,
            device=image.device,
        )
        y_grid, x_grid = torch.meshgrid(y, x, indexing="ij")

        lidar = torch.zeros(
            (
                image.shape[0],
                2,
                config.lidar_config.bev_height_pixel,
                config.lidar_config.bev_width_pixel,
            ),
            device=image.device,
            dtype=image.dtype,
        )
        lidar[:, 0] = y_grid.unsqueeze(0)
        lidar[:, 1] = x_grid.unsqueeze(0)
        return lidar

    @override
    def forward(
        self,
        image: jt.Float[torch.Tensor, "batch 3 height width"],
        lidar: jt.Float[
            torch.Tensor,
            "batch lidar_channels lidar_height lidar_width",
        ]
        | None,
        camera_from_bev: jt.Float[torch.Tensor, "batch frames views 4 4"] | None = None,
        camera_model: jt.Float[torch.Tensor, "batch frames views parameters"] | None = None,
    ) -> BevEncoding:
        """
        Encodes the image and the LiDAR, fusing the two branches after each of the four stages.

        Args:
            image: RGB image, values in [0, 255].
            lidar: rasterized LiDAR; ignored and may be None in latent mode.
            camera_from_bev: each canvas row's and tile's camera from the BEV frame; needed with camera_ray_embedding.
            camera_model: each canvas row's and tile's lens; needed with camera_ray_embedding.

        Returns:
            the BEV features, once per canvas row when a BEV head supervises the past frames since the fusion makes one
            BEV of the whole canvas; the image features split into the canvas rows; the last stage's register
            tokens, None without registers; and the image features again as the one map that holds every frame and
            view of the canvas.
        """
        image_features = self.image_normalization(image)
        image_stages = _stages(self.vision_encoder)
        lidar_stages = _stages(self.lidar_encoder)
        if self._config.bev_encoder_config.latent:
            # Every sample's latent grid is the same, so the first stage sees one sample's copies.
            lidar_features = stage_on_identical_samples(
                functools.partial(_run_blocks, lidar_stages[0]),
                self._latent_lidar_grid(image[:1]),
                image.shape[0],
            )
        else:
            assert lidar is not None, "LiDAR raster is required outside of latent mode!"
            lidar_features = _run_blocks(lidar_stages[0], lidar)

        fusion_registers: torch.Tensor | None = None
        for i in range(4):
            image_features = _run_blocks(image_stages[i], image_features)
            if i > 0:
                lidar_features = _run_blocks(lidar_stages[i], lidar_features)
            image_features, lidar_features, stage_registers = self.fuse_features(
                image_features,
                lidar_features,
                i,
                camera_from_bev,
                camera_model,
            )
            if stage_registers is not None:
                fusion_registers = stage_registers
        camera = self._config.camera_config
        num_rows = 1 + camera.num_past_camera_rows if camera.past_camera_offset_us else 1
        return BevEncoding(
            bev_frames=[lidar_features],
            image_frames=list(image_features.chunk(num_rows, dim=2)),
            registers=fusion_registers,
            frame_image_features=image_features[:, None, None],
        )

    def forward_layer_block(
        self,
        layers: Iterator[tuple[str, Any]],
        return_layers: dict[str, str],
        features: jt.Float[
            torch.Tensor,
            "batch in_channels in_height in_width",
        ],
    ) -> jt.Float[torch.Tensor, "batch out_channels out_height out_width"]:
        """
        Runs a timm encoder from its current layer up to its next feature-returning layer.

        Args:
            layers: iterator starting at the current layer block of the target network.
            return_layers: timm dictionary describing at which intermediate layers features are returned.
            features: input features.

        Returns:
            processed features.
        """
        for name, module in layers:
            features = module(features)
            if name in return_layers:
                break
        return features

    def fuse_features(
        self,
        image_features: jt.Float[
            torch.Tensor,
            "batch img_channels img_height img_width",
        ],
        lidar_features: jt.Float[
            torch.Tensor,
            "lidar_batch bev_channels bev_height bev_width",
        ],
        layer_idx: int,
        camera_from_bev: jt.Float[torch.Tensor, "batch frames views 4 4"] | None = None,
        camera_model: jt.Float[torch.Tensor, "batch frames views parameters"] | None = None,
    ) -> tuple[
        jt.Float[torch.Tensor, "batch img_channels img_height img_width"],
        jt.Float[torch.Tensor, "batch bev_channels bev_height bev_width"],
        jt.Float[torch.Tensor, "batch registers img_channels"] | None,
    ]:
        """
        Fuses the image and LiDAR features of one stage with its fusion transformer.

        Args:
            image_features: features from the image branch.
            lidar_features: features from the LiDAR branch.
            layer_idx: index of the fusion stage.
            camera_from_bev: each canvas row's and tile's camera from the BEV frame; needed with camera_ray_embedding.
            camera_model: each canvas row's and tile's lens; needed with camera_ray_embedding.

        Returns:
            image_features and lidar_features with added features from the other branch, and the stage's register
            tokens, None for a stage without registers.
        """
        image_embd_layer = self.with_rays(self.avgpool_img(image_features), layer_idx, camera_from_bev, camera_model)
        lidar_embd_layer = self.avgpool_lidar(lidar_features)
        lidar_embd_layer = self.lidar_channel_to_img[layer_idx](
            lidar_embd_layer,
        )

        image_features_layer, lidar_features_layer, registers = self.transformers[layer_idx](
            image_embd_layer,
            lidar_embd_layer,
        )

        lidar_features_layer = self.img_channel_to_lidar[layer_idx](
            lidar_features_layer,
        )
        return (
            upsample_add(image_features, image_features_layer),
            upsample_add(lidar_features, lidar_features_layer),
            registers,
        )

    def with_rays(
        self,
        image_tokens: jt.Float[torch.Tensor, "batch img_channels canvas_vert canvas_horz"],
        stage_index: int,
        camera_from_bev: jt.Float[torch.Tensor, "batch frames views 4 4"] | None,
        camera_model: jt.Float[torch.Tensor, "batch frames views parameters"] | None,
    ) -> jt.Float[torch.Tensor, "batch img_channels canvas_vert canvas_horz"]:
        """
        Adds the stage's ray embedding to the image tokens of the whole canvas; without camera_ray_embedding, nothing.

        Args:
            image_tokens: the pooled image tokens of the canvas, frames stacked and views side by side.
            stage_index: the fusion stage.
            camera_from_bev: each canvas row's and tile's camera from the BEV frame.
            camera_model: each canvas row's and tile's lens.

        Returns:
            the image tokens with their rays.

        Raises:
            ValueError: if camera_ray_embedding is on but the camera geometry is missing.
        """
        if self.ray_embeddings is None:
            return image_tokens
        if camera_from_bev is None or camera_model is None:
            raise ValueError("camera_ray_embedding needs the camera geometry of the canvas.")
        return self.ray_embeddings[stage_index](image_tokens, camera_from_bev, camera_model)


class GPT(nn.Module):
    """GPT-style transformer that fuses image and LiDAR tokens with self-attention over both."""

    def __init__(
        self,
        n_embd: int,
        n_head: int,
        n_layer: int,
        config: TransfuserConfig,
        num_registers: int = 0,
        num_attention_sinks: int = 0,
    ):
        """
        Initializes the GPT fusion transformer.

        Args:
            n_embd: embedding dimension (number of feature channels).
            n_head: attention heads per transformer layer.
            n_layer: transformer layers.
            config: global config dataclass of TransFuser.
            num_registers: learned register tokens appended to the image and LiDAR tokens, which the planning decoder
                reads.
            num_attention_sinks: learned tokens appended after the registers, which nothing reads.
        """
        super().__init__()  # pyright: ignore[reportUnknownMemberType]
        self.n_embd = n_embd
        self._config = config

        self.pos_emb = nn.Parameter(
            torch.zeros(
                1,
                config.camera_config.img_vert_anchors * config.camera_config.img_horz_anchors
                + config.lidar_config.lidar_bev_grid_rows * config.lidar_config.lidar_bev_grid_cols,
                n_embd,
            ),
        )
        self.drop = nn.Dropout(config.bev_encoder_config.embd_pdrop)
        self.blocks = nn.Sequential(
            *[
                Block(
                    n_embd,
                    n_head,
                    config.bev_encoder_config.block_exp,
                    config.bev_encoder_config.attn_pdrop,
                    config.bev_encoder_config.resid_pdrop,
                )
                for _ in range(n_layer)
            ],
        )
        self.ln_f = nn.LayerNorm(n_embd)
        self.apply(self._init_weights)
        # No positional embedding: a learned register already is its own identity.
        # The registers the planning decoder reads, then the attention sinks.
        self.num_read_registers = num_registers
        num_tokens = num_registers + num_attention_sinks
        self.registers = nn.Parameter(torch.randn(1, num_tokens, n_embd) * 0.02) if num_tokens else None

    def _init_weights(self, module: nn.Module) -> None:
        """
        Initializes weights for linear and layer norm modules.

        Args:
            module: torch module to initialize (Linear or LayerNorm).
        """
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(
                mean=self._config.bev_encoder_config.gpt_linear_layer_init_mean,
                std=self._config.bev_encoder_config.gpt_linear_layer_init_std,
            )
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(
                self._config.bev_encoder_config.gpt_layer_norm_init_weight,
            )

    def frame_position_embedding(self, num_frames: int) -> jt.Float[torch.Tensor, "frames tokens channels"]:
        """
        The position embedding of one canvas row's image tokens and the LiDAR tokens, for each row.

        pos_emb covers the image tokens of the whole canvas, rows top to bottom and oldest first, then the LiDAR tokens;
        a frame fused on its own takes its row's slice.

        Args:
            num_frames: canvas rows.

        Returns:
            per frame, oldest first, the position embedding of its image tokens followed by that of the LiDAR tokens.
        """
        camera = self._config.camera_config
        num_image_tokens = camera.img_vert_anchors * camera.img_horz_anchors
        image_part = self.pos_emb[0, :num_image_tokens].view(num_frames, num_image_tokens // num_frames, self.n_embd)
        lidar_part = self.pos_emb[0, num_image_tokens:].expand(num_frames, -1, -1)
        return torch.cat([image_part, lidar_part], dim=1)

    @override
    def forward(
        self,
        image_tensor: jt.Float[
            torch.Tensor,
            "batch channels img_vert img_horz",
        ],
        lidar_tensor: jt.Float[
            torch.Tensor,
            "batch channels bev_rows bev_cols",
        ],
        position_embedding: jt.Float[torch.Tensor, "#batch tokens channels"] | None = None,
    ) -> tuple[
        jt.Float[torch.Tensor, "batch channels img_vert img_horz"],
        jt.Float[torch.Tensor, "batch channels bev_rows bev_cols"],
        jt.Float[torch.Tensor, "batch registers channels"] | None,
    ]:
        """
        Fuses the pooled image and LiDAR grids.

        Args:
            image_tensor: pooled image grid.
            lidar_tensor: pooled LiDAR grid.
            position_embedding: the image and LiDAR tokens' position embedding per sample; None takes pos_emb, made for
                the image tokens of the whole canvas.

        Returns:
            the fused image and LiDAR grids, and the registers after fusion or None.
        """
        bz = lidar_tensor.shape[0]
        lidar_h, lidar_w = lidar_tensor.shape[2:4]
        img_h, img_w = image_tensor.shape[2:4]

        image_tensor = image_tensor.permute(0, 2, 3, 1).contiguous().view(bz, -1, self.n_embd)
        lidar_tensor = lidar_tensor.permute(0, 2, 3, 1).contiguous().view(bz, -1, self.n_embd)

        token_embeddings = torch.cat((image_tensor, lidar_tensor), dim=1)

        x = (self.pos_emb if position_embedding is None else position_embedding) + token_embeddings
        if self.registers is not None:
            x = torch.cat((x, self.registers.expand(bz, -1, -1)), dim=1)
        x = self.drop(x)
        x = self.blocks(x)
        x = self.ln_f(x)

        num_img_tokens = img_h * img_w
        num_lidar_tokens = lidar_h * lidar_w
        image_tensor_out = x[:, :num_img_tokens, :].view(bz, img_h, img_w, -1).permute(0, 3, 1, 2).contiguous()
        lidar_tensor_out = (
            x[:, num_img_tokens : num_img_tokens + num_lidar_tokens, :]
            .view(bz, lidar_h, lidar_w, -1)
            .permute(0, 3, 1, 2)
            .contiguous()
        )
        # The attention sinks end here.
        first_register = num_img_tokens + num_lidar_tokens
        registers_out = (
            x[:, first_register : first_register + self.num_read_registers, :] if self.num_read_registers else None
        )

        return image_tensor_out, lidar_tensor_out, registers_out


class Block(nn.Module):
    """Pre-norm transformer block with self-attention and an MLP."""

    def __init__(
        self,
        n_embd: int,
        n_head: int,
        block_exp: int,
        attn_pdrop: float,
        resid_pdrop: float,
    ):
        """
        Initializes a transformer block.

        Args:
            n_embd: embedding dimension (feature channels).
            n_head: number of attention heads.
            block_exp: expansion factor for MLP hidden dimension.
            attn_pdrop: dropout probability for attention weights.
            resid_pdrop: dropout probability for residual connections.
        """
        super().__init__()  # pyright: ignore[reportUnknownMemberType]
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
        self.attn = SelfAttention(n_embd, n_head, attn_pdrop, resid_pdrop)
        self.mlp = nn.Sequential(
            nn.Linear(n_embd, block_exp * n_embd),
            nn.SiLU(True),
            nn.Linear(block_exp * n_embd, n_embd),
            nn.Dropout(resid_pdrop),
        )

    @override
    def forward(
        self,
        x: jt.Float[torch.Tensor, "batch tokens channels"],
    ) -> jt.Float[torch.Tensor, "batch tokens channels"]:
        """
        Applies self-attention and the MLP, each with a residual connection.

        Args:
            x: input tokens.

        Returns:
            the output tokens.
        """
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class SelfAttention(nn.Module):
    """Multi-head self-attention."""

    def __init__(
        self,
        n_embd: int,
        n_head: int,
        attn_pdrop: float,
        resid_pdrop: float,
    ):
        """
        Initializes multi-head self-attention.

        Args:
            n_embd: embedding dimension (must be divisible by n_head).
            n_head: number of attention heads.
            attn_pdrop: dropout probability for attention weights.
            resid_pdrop: dropout probability for output projection.
        """
        super().__init__()  # pyright: ignore[reportUnknownMemberType]
        assert n_embd % n_head == 0
        self.key = nn.Linear(n_embd, n_embd)
        self.query = nn.Linear(n_embd, n_embd)
        self.value = nn.Linear(n_embd, n_embd)
        self.dropout = attn_pdrop
        self.resid_drop = nn.Dropout(resid_pdrop)
        self.proj = nn.Linear(n_embd, n_embd)
        self.n_head = n_head

    @override
    def forward(
        self,
        x: jt.Float[torch.Tensor, "batch tokens channels"],
    ) -> jt.Float[torch.Tensor, "batch tokens channels"]:
        """
        Computes multi-head self-attention.

        Args:
            x: input tokens.

        Returns:
            the attention output.
        """
        y = fusion_self_attention(
            x,
            self.key,
            self.query,
            self.value,
            self.n_head,
            self.dropout if self.training else 0.0,
        )
        return self.resid_drop(self.proj(y))


@kernelizable
def fusion_self_attention(
    x: jt.Float[torch.Tensor, "batch tokens channels"],
    key: nn.Linear,
    query: nn.Linear,
    value: nn.Linear,
    n_head: int,
    dropout_p: float,
) -> jt.Float[torch.Tensor, "batch tokens channels"]:
    """
    Projects the tokens to keys, queries and values and attends over them with n_head heads.

    Args:
        x: the tokens.
        key: the key projection.
        query: the query projection.
        value: the value projection.
        n_head: number of attention heads.
        dropout_p: attention dropout probability.

    Returns:
        the attention output, heads concatenated, before the output projection.
    """
    b, t, c = x.size()
    k = key(x).view(b, t, n_head, c // n_head).transpose(1, 2)  # (b, nh, t, hs)
    q = query(x).view(b, t, n_head, c // n_head).transpose(1, 2)  # (b, nh, t, hs)
    v = value(x).view(b, t, n_head, c // n_head).transpose(1, 2)  # (b, nh, t, hs)
    y = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=dropout_p, is_causal=False)
    return y.transpose(1, 2).contiguous().view(b, t, c)


# One frame's pooled image tokens, one [B, C_stage, row_vert_anchors, img_horz_anchors] grid per fusion stage.
FrameTokens: TypeAlias = list[torch.Tensor]


class StreamingBevEncoder(BevEncoder):
    """
    Latent TransFuser BEV encoder that encodes every canvas row on its own and adds the fusion back into the BEV only.

    A frame's image tokens depend on that frame alone, so a stream can encode each frame once and reuse its tokens.
    With bev_per_frame every frame has its own BEV: each fusion stage fuses a frame's BEV with that frame's image
    tokens, the frames as batch rows, then all frames' BEV tokens attend to each other.
    """

    encodes_rows = True

    def __init__(self, config: TransfuserConfig, vision_encoder_pretrained: bool):
        """
        Initializes the BEV encoder with the image tokens pooled per canvas row.

        Args:
            config: global config dataclass of TransFuser.
            vision_encoder_pretrained: whether timm fetches pretrained image encoder weights.
        """
        super().__init__(config, vision_encoder_pretrained)
        camera = config.camera_config
        self.num_frames = 1 + camera.num_past_camera_rows if camera.past_camera_offset_us else 1
        if not config.bev_encoder_config.latent:
            raise ValueError(f"{type(self).__name__} needs latent mode: the LiDAR raster has no past frames.")
        if camera.img_vert_anchors % self.num_frames:
            raise ValueError(
                f"image_height {camera.image_height} does not split into {self.num_frames} rows of whole image tokens.",
            )
        self.row_height = camera.image_height // self.num_frames
        row_vert_anchors = camera.img_vert_anchors // self.num_frames
        self.avgpool_img = EvenAdaptiveAvgPool2d((row_vert_anchors, camera.img_horz_anchors))
        bev_encoder_config = config.bev_encoder_config
        self.bev_per_frame = bev_encoder_config.bev_per_frame
        # Per stage, the self-attention over every frame's BEV tokens and the frames' embedding, zero at the start.
        self.frame_bev_attention: nn.ModuleList | None = None
        self.frame_bev_embedding: nn.ParameterList | None = None
        if self.bev_per_frame:
            gpts = [cast(GPT, gpt) for gpt in self.transformers]
            self.frame_bev_attention = nn.ModuleList(
                [
                    SelfAttentionBlock(
                        gpt.n_embd,
                        cast(Block, gpt.blocks[0]).attn.n_head,
                        bev_encoder_config.block_exp * gpt.n_embd,
                        bev_encoder_config.attn_pdrop,
                        bev_encoder_config.resid_pdrop,
                    )
                    for gpt in gpts
                ],
            )
            self.frame_bev_embedding = nn.ParameterList(
                [nn.Parameter(torch.zeros(self.num_frames, 1, gpt.n_embd)) for gpt in gpts],
            )

    def split_canvas_into_frames(
        self,
        image: jt.Float[torch.Tensor, "batch 3 height width"],
    ) -> jt.Float[torch.Tensor, "batch frames 3 row_height width"]:
        """
        Splits the camera canvas into its frames.

        Args:
            image: the camera canvas, past rows oldest on top above the current row.

        Returns:
            the frames, oldest first.
        """
        batch_size, channels, _, width = image.shape
        return image.reshape(batch_size, channels, self.num_frames, self.row_height, width).transpose(1, 2)

    def encode_frame(
        self,
        image: jt.Float[torch.Tensor, "batch 3 row_height width"],
    ) -> tuple[FrameTokens, jt.Float[torch.Tensor, "batch image_channels feat_height feat_width"]]:
        """
        Runs the image encoder over one frame.

        Args:
            image: the frame, values in [0, 255].

        Returns:
            the frame's tokens and its last image feature map.
        """
        image_features = self.image_normalization(image)
        image_layers = iter(self.vision_encoder.items())
        image_return_layers = _return_layers(self.vision_encoder)
        if len(image_return_layers) > 4:
            image_features = self.forward_layer_block(image_layers, image_return_layers, image_features)
        frame_tokens: FrameTokens = []
        for _ in range(4):
            image_features = self.forward_layer_block(image_layers, image_return_layers, image_features)
            frame_tokens.append(self.avgpool_img(image_features))
        return frame_tokens, image_features

    def fuse_stage(
        self,
        stage_index: int,
        image_tokens: jt.Float[torch.Tensor, "batch img_channels row_vert img_horz"],
        past_image_tokens: list[jt.Float[torch.Tensor, "batch img_channels row_vert img_horz"]],
        lidar_features: jt.Float[torch.Tensor, "lidar_batch bev_channels bev_height bev_width"],
        camera_from_bev: jt.Float[torch.Tensor, "batch frames views 4 4"] | None = None,
        camera_model: jt.Float[torch.Tensor, "batch frames views parameters"] | None = None,
    ) -> tuple[
        jt.Float[torch.Tensor, "lidar_batch bev_channels bev_rows bev_cols"],
        jt.Float[torch.Tensor, "batch registers img_channels"] | None,
    ]:
        """
        Fuses one stage's BEV tokens with the frames' image tokens, stacked oldest on top like the canvas rows.

        Args:
            stage_index: the fusion stage.
            image_tokens: the current frame's pooled image tokens.
            past_image_tokens: the past frames' pooled image tokens nearest first; the oldest one repeats for missing
                frames.
            lidar_features: the BEV branch's feature map.
            camera_from_bev: every canvas row's and tile's camera from the BEV frame; needed with camera_ray_embedding.
            camera_model: every canvas row's and tile's lens; needed with camera_ray_embedding.

        Returns:
            the fused BEV tokens in BEV channels, and the stage's registers or None.
        """
        frames = [image_tokens, *past_image_tokens]
        frames += [frames[-1]] * (self.num_frames - len(frames))
        if self.bev_per_frame:
            return self._fuse_stage_per_frame(stage_index, frames[::-1], lidar_features, camera_from_bev, camera_model)
        canvas_tokens = self.with_rays(torch.cat(frames[::-1], dim=2), stage_index, camera_from_bev, camera_model)
        _, lidar_fused, registers = self.transformers[stage_index](
            canvas_tokens,
            self.lidar_channel_to_img[stage_index](self.avgpool_lidar(lidar_features)),
        )
        return self.img_channel_to_lidar[stage_index](lidar_fused), registers

    def _fuse_stage_per_frame(
        self,
        stage_index: int,
        frames: list[jt.Float[torch.Tensor, "batch img_channels row_vert img_horz"]],
        lidar_features: jt.Float[torch.Tensor, "batch_frames bev_channels bev_height bev_width"],
        camera_from_bev: jt.Float[torch.Tensor, "batch frames views 4 4"] | None,
        camera_model: jt.Float[torch.Tensor, "batch frames views parameters"] | None,
    ) -> tuple[
        jt.Float[torch.Tensor, "batch_frames bev_channels bev_rows bev_cols"],
        jt.Float[torch.Tensor, "batch registers img_channels"] | None,
    ]:
        """
        Fuses every frame's BEV with that frame's image tokens, then lets all frames' BEV tokens attend to each other.

        Args:
            stage_index: the fusion stage.
            frames: every frame's pooled image tokens, oldest first.
            lidar_features: every frame's BEV branch feature map, (batch x frames) rows, the frames oldest first.
            camera_from_bev: every frame's cameras from the BEV frame; needed with camera_ray_embedding.
            camera_model: every frame's lenses; needed with camera_ray_embedding.

        Returns:
            every frame's fused BEV tokens in BEV channels, (batch x frames) rows, and the current frame's registers or
            None.
        """
        assert self.frame_bev_attention is not None
        assert self.frame_bev_embedding is not None
        batch, num_frames = frames[0].shape[0], len(frames)
        image_tokens = torch.stack(frames, dim=1).flatten(0, 1)
        # Each frame's rows of the camera geometry, so its tokens carry the rays of its own cameras.
        frame_cameras = None if camera_from_bev is None else camera_from_bev.flatten(0, 1)[:, None]
        frame_lenses = None if camera_model is None else camera_model.flatten(0, 1)[:, None]
        image_tokens = self.with_rays(image_tokens, stage_index, frame_cameras, frame_lenses)
        gpt = cast(GPT, self.transformers[stage_index])
        position_embedding = gpt.frame_position_embedding(num_frames).repeat(batch, 1, 1)
        _, lidar_fused, registers = gpt(
            image_tokens,
            self.lidar_channel_to_img[stage_index](self.avgpool_lidar(lidar_features)),
            position_embedding,
        )
        channels, rows, cols = lidar_fused.shape[1:]
        tokens = lidar_fused.flatten(2).transpose(1, 2).reshape(batch, num_frames, rows * cols, channels)
        embedding = self.frame_bev_embedding[stage_index].to(tokens.dtype).expand(batch, -1, rows * cols, -1)
        tokens = cast(SelfAttentionBlock, self.frame_bev_attention[stage_index])(
            tokens.flatten(1, 2),
            embedding.flatten(1, 2),
        )
        lidar_fused = (
            tokens.view(batch * num_frames, rows * cols, channels)
            .transpose(1, 2)
            .reshape(
                batch * num_frames,
                channels,
                rows,
                cols,
            )
        )
        if registers is not None:
            registers = registers.view(batch, num_frames, *registers.shape[1:])[:, -1]
        return self.img_channel_to_lidar[stage_index](lidar_fused), registers

    def fuse(
        self,
        frame_tokens: FrameTokens,
        past_frame_tokens: list[FrameTokens],
        camera_from_bev: jt.Float[torch.Tensor, "batch frames views 4 4"] | None = None,
        camera_model: jt.Float[torch.Tensor, "batch frames views parameters"] | None = None,
    ) -> tuple[
        list[jt.Float[torch.Tensor, "batch bev_channels bev_height bev_width"]],
        jt.Float[torch.Tensor, "batch registers image_channels"] | None,
    ]:
        """
        Runs the BEV branch, each stage fusing the BEV tokens with the current and past frames' image tokens.

        Args:
            frame_tokens: the current frame's tokens.
            past_frame_tokens: the past frames' tokens nearest first, filled as fuse_stage does.
            camera_from_bev: every canvas row's and tile's camera from the BEV frame; needed with camera_ray_embedding.
            camera_model: every canvas row's and tile's lens; needed with camera_ray_embedding.

        Returns:
            the BEV features, one per frame oldest first with bev_per_frame, else the one for all frames, and the last
            stage's registers.
        """
        lidar_features = self._latent_lidar_grid(frame_tokens[0])
        batch = lidar_features.shape[0]
        if self.bev_per_frame:
            # Every frame's BEV branch starts from the same latent grid, (batch x frames) rows.
            lidar_features = lidar_features[:, None].expand(-1, self.num_frames, -1, -1, -1).flatten(0, 1)
        lidar_layers = iter(self.lidar_encoder.items())
        lidar_return_layers = _return_layers(self.lidar_encoder)
        if len(lidar_return_layers) > 4:
            lidar_features = self.forward_layer_block(lidar_layers, lidar_return_layers, lidar_features)

        fusion_registers: torch.Tensor | None = None
        for i in range(4):
            lidar_features = self.forward_layer_block(lidar_layers, lidar_return_layers, lidar_features)
            lidar_fused, stage_registers = self.fuse_stage(
                i,
                frame_tokens[i],
                [past[i] for past in past_frame_tokens],
                lidar_features,
                camera_from_bev,
                camera_model,
            )
            lidar_features = upsample_add(lidar_features, lidar_fused)
            if stage_registers is not None:
                fusion_registers = stage_registers
        if self.bev_per_frame:
            return list(
                lidar_features.view(batch, self.num_frames, *lidar_features.shape[1:]).unbind(1),
            ), fusion_registers
        return [lidar_features], fusion_registers

    def stream(
        self,
        image: jt.Float[torch.Tensor, "batch 3 row_height width"],
        past_frame_tokens: list[FrameTokens],
        lidar: jt.Float[torch.Tensor, "batch lidar_channels lidar_height lidar_width"] | None,
        camera_from_bev: jt.Float[torch.Tensor, "batch frames views 4 4"] | None = None,
        camera_model: jt.Float[torch.Tensor, "batch frames views parameters"] | None = None,
    ) -> tuple[BevEncoding, FrameTokens]:
        """
        Encodes one frame and fuses it with the tokens the past frames returned.

        Args:
            image: the current frame, values in [0, 255].
            past_frame_tokens: the past frames' tokens nearest first, one past_camera_offset_us apart, possibly fewer
                than num_past_camera_rows.
            lidar: ignored, latent mode reads no LiDAR.
            camera_from_bev: every canvas row's and tile's camera from the BEV frame; needed with camera_ray_embedding.
            camera_model: every canvas row's and tile's lens; needed with camera_ray_embedding.

        Returns:
            the BEV features, the current frame's image features and the last stage's registers, and the current
            frame's tokens for the later frames.
        """
        del lidar
        frame_tokens, image_features = self.encode_frame(image)
        bev_frames, fusion_registers = self.fuse(frame_tokens, past_frame_tokens, camera_from_bev, camera_model)
        encoding = BevEncoding(bev_frames=bev_frames[-1:], image_frames=[image_features], registers=fusion_registers)
        return encoding, frame_tokens

    @override
    def forward(
        self,
        image: jt.Float[torch.Tensor, "batch 3 height width"],
        lidar: jt.Float[torch.Tensor, "batch lidar_channels lidar_height lidar_width"] | None,
        camera_from_bev: jt.Float[torch.Tensor, "batch frames views 4 4"] | None = None,
        camera_model: jt.Float[torch.Tensor, "batch frames views parameters"] | None = None,
    ) -> BevEncoding:
        """
        Encodes all canvas rows in one batch, then fuses them.

        Args:
            image: the camera canvas, values in [0, 255].
            lidar: ignored, latent mode reads no LiDAR.
            camera_from_bev: every canvas row's and tile's camera from the BEV frame; needed with camera_ray_embedding.
            camera_model: every canvas row's and tile's lens; needed with camera_ray_embedding.

        Returns:
            the BEV features, once per frame when a BEV head supervises the past frames since the fusion makes one BEV
            of all frames; every frame's image features; the last stage's registers; and every frame's image
            features, a frame's views side by side in one map.
        """
        del lidar
        frames = self.split_canvas_into_frames(image)
        batch_size = frames.shape[0]
        frame_tokens, image_features = self.encode_frame(frames.flatten(0, 1))
        frame_tokens_by_frame = [
            stage_tokens.reshape(batch_size, self.num_frames, *stage_tokens.shape[1:]).unbind(1)
            for stage_tokens in frame_tokens
        ]
        frames_newest_first = [
            [stage_tokens[frame_index] for stage_tokens in frame_tokens_by_frame]
            for frame_index in reversed(range(self.num_frames))
        ]
        bev_frames, fusion_registers = self.fuse(
            frames_newest_first[0],
            frames_newest_first[1:],
            camera_from_bev,
            camera_model,
        )
        frame_image_features = image_features.reshape(batch_size, self.num_frames, *image_features.shape[1:])
        return BevEncoding(
            # Every frame's BEV when a BEV head supervises the past (bev_per_frame), else the current one; the policy
            # scores the past ones in training only.
            bev_frames=bev_frames if self._config.supervises_past_bev else bev_frames[-1:],
            image_frames=list(frame_image_features.unbind(1)),
            registers=fusion_registers,
            frame_image_features=frame_image_features[:, :, None],
        )
