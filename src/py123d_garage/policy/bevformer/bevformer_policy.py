# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""BEVFormer: deformable spatial cross-attention from BEV queries into every camera, over the shared BEV policy."""

from __future__ import annotations

import torch
from typing_extensions import override

from py123d_garage.common.config_help.import_string import import_string
from py123d_garage.config.schema.policy.bevformer_config import BevEncoderConfig, BevformerConfig
from py123d_garage.config.schema.policy.policy_config import PolicyConfig
from py123d_garage.policy.base_bev.base_bev_policy import BaseBevPolicy
from py123d_garage.policy.base_bev.bev_encoder import BevEncoding
from py123d_garage.policy.base_bev.features import BevCameraGeometryFeatures
from py123d_garage.policy.bevformer.bev_encoder import BevEncoder


class BevformerPolicy(BaseBevPolicy[BevformerConfig, BevEncoder, torch.Tensor]):
    """BEVFormer: a camera BEV encoder with the shared planning decoder and perception heads."""

    def __init__(self, config: PolicyConfig):
        """
        Stores the config; build_model creates the modules.

        Args:
            config: policy config holding a bevformer_config block.
        """
        assert config.bevformer_config is not None, (
            "the target names BevformerPolicy but no bevformer_config block is declared"
        )
        super().__init__(config.bevformer_config)

    @property
    @override
    def bev_encoder_config(self) -> BevEncoderConfig:
        """Inherited, see superclass."""
        return self._config.bev_encoder_config

    @override
    def build_bev_encoder(self, vision_encoder_pretrained: bool) -> BevEncoder:
        """Inherited, see superclass; the class bev_encoder_target names."""
        bev_encoder_class: type[BevEncoder] = import_string(self._config.bev_encoder_config.bev_encoder_target)
        return bev_encoder_class(self._config, vision_encoder_pretrained=vision_encoder_pretrained)

    @override
    def encode(
        self,
        features: BevCameraGeometryFeatures,
    ) -> BevEncoding:
        """Inherited, see superclass."""
        return self.bev_encoder(features.camera_feature.float(), features.camera_from_bev, features.camera_model)

    @override
    def stream(
        self,
        features: BevCameraGeometryFeatures,
        past_frames: list[torch.Tensor],
    ) -> tuple[BevEncoding, torch.Tensor]:
        """Inherited, see superclass; a frame is kept as its image features."""
        bev_encoder = self.bev_encoder
        current_frame = features.camera_feature[..., -bev_encoder.row_height :, :].float()
        return bev_encoder.stream(current_frame, past_frames, features.camera_from_bev, features.camera_model)
