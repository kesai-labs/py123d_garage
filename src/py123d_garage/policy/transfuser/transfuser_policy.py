# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""TransFuser: GPT fusion of image and LiDAR (or latent) feature maps, over the shared BEV policy."""

from __future__ import annotations

import torch
from py123d.api import SceneAPI
from typing_extensions import override

from py123d_garage.api.abstract_policy import CacheTensorSpec
from py123d_garage.cache.codec import PngCodec
from py123d_garage.common.config_help.import_string import import_string
from py123d_garage.config.schema.policy.policy_config import PolicyConfig
from py123d_garage.config.schema.policy.transfuser_config import BevEncoderConfig, TransfuserConfig
from py123d_garage.policy.base_bev.base_bev_policy import BaseBevPolicy
from py123d_garage.policy.base_bev.bev_encoder import BevEncoding
from py123d_garage.policy.base_bev.features import BevCameraGeometryFeatures, build_lidar_feature
from py123d_garage.policy.transfuser.bev_encoder import (
    BevEncoder,
    FrameTokens,
    StreamingBevEncoder,
)


class TransfuserPolicy(BaseBevPolicy[TransfuserConfig, BevEncoder, FrameTokens]):
    """TransFuser: a camera and optional LiDAR BEV encoder with the shared planning decoder and perception heads."""

    def __init__(self, config: PolicyConfig):
        """
        Stores the config; build_model creates the modules.

        Args:
            config: policy config holding a transfuser_config block.

        Raises:
            ValueError: if the camera rotate-shift is on without latent mode or without the camera ray embedding.
        """
        assert config.transfuser_config is not None, (
            "the target names TransfuserPolicy but no transfuser_config block is declared"
        )
        super().__init__(config.transfuser_config)
        if self._perturbs:
            if not self._config.bev_encoder_config.latent:
                raise ValueError(
                    "the camera rotate-shift needs latent mode: the LiDAR raster does not move with the frame.",
                )
            if not self._config.bev_encoder_config.camera_ray_embedding:
                raise ValueError(
                    "the camera rotate-shift needs camera_ray_embedding: the fusion sees the frame move only there.",
                )

    @property
    @override
    def bev_encoder_config(self) -> BevEncoderConfig:
        """Inherited, see superclass."""
        return self._config.bev_encoder_config

    @override
    def build_bev_encoder(self, vision_encoder_pretrained: bool) -> BevEncoder:
        """Inherited, see superclass; the class bev_encoder_target names."""
        bev_encoder_class: type[BevEncoder] = import_string(
            self._config.bev_encoder_config.bev_encoder_target,
        )
        return bev_encoder_class(self._config, vision_encoder_pretrained=vision_encoder_pretrained)

    @override
    def build_lidar_feature(self, scene_api: SceneAPI, cached: dict[str, torch.Tensor]) -> torch.Tensor | None:
        """Inherited, see superclass; the LiDAR raster unless the encoder is latent."""
        if self._config.bev_encoder_config.latent:
            return None
        return cached["lidar_feature"] if "lidar_feature" in cached else build_lidar_feature(scene_api, self._config)

    @override
    def _permanent_cache_specs(self) -> dict[str, CacheTensorSpec]:
        """
        The shared tensors, and the LiDAR raster unless the encoder is latent.

        Returns:
            spec by tensor name.
        """
        tensors = super()._permanent_cache_specs()
        if not self._config.bev_encoder_config.latent:
            lidar = self._config.lidar_config
            tensors["lidar_feature"] = CacheTensorSpec(
                codec=PngCodec(quantization_scale=255),
                signature={
                    **self.bev_grid_signature(),
                    "max_lidar_points_per_bev_pixel": str(
                        lidar.max_lidar_points_per_bev_pixel,
                    ),
                    "lidar_max_height_m": str(lidar.lidar_max_height_m),
                    "lidar_min_height_m": str(lidar.lidar_min_height_m),
                    "lidar_ground_z_m": str(lidar.lidar_ground_z_m),
                    "remove_lidar_ground_points": str(
                        lidar.remove_lidar_ground_points,
                    ),
                    "ground_removal": "fitted_plane" if lidar.fit_ground_plane else "fixed_z",
                    "lidar_horizon_us": str(lidar.lidar_horizon_us),
                    "lidar_interval_us": str(lidar.lidar_interval_us),
                },
            )
        return tensors

    @override
    def encode(
        self,
        features: BevCameraGeometryFeatures,
    ) -> BevEncoding:
        """Inherited, see superclass; with the LiDAR raster unless the encoder is latent."""
        lidar = None if self._config.bev_encoder_config.latent else features.lidar_feature
        return self.bev_encoder(
            features.camera_feature.float(),
            lidar,
            features.camera_from_bev,
            features.camera_model,
        )

    @override
    def stream(
        self,
        features: BevCameraGeometryFeatures,
        past_frames: list[FrameTokens],
    ) -> tuple[BevEncoding, FrameTokens]:
        """Inherited, see superclass; a frame is kept as its tokens, camera only."""
        bev_encoder = self.bev_encoder
        assert isinstance(bev_encoder, StreamingBevEncoder), "the streaming forward needs a streaming bev_encoder"
        current_frame = features.camera_feature[..., -bev_encoder.row_height :, :].float()
        return bev_encoder.stream(current_frame, past_frames, None, features.camera_from_bev, features.camera_model)
